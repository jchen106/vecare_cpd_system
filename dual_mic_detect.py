# -*- coding: utf-8 -*-
"""双麦克风活体检测：两个单声道文件配对 + 每麦独立检测 + 结果 OR。

============================================================
这是**新增**的独立检测程序，不改动任何现有检测代码（core.* 原样复用）。

适用场景：两个麦克风各自录成**独立的单声道文件**（无法录成双声道），
放在同一目录下，靠文件名里的固定标识区分前后/左右麦克风，例如：:

    demo_empty_front_mic_01.flac   ← 麦克风0（前）
    demo_empty_rear_mic_01.flac    ← 麦克风1（后）

两个文件通过「去掉麦克风标识后的剩余部分」配对；同一对文件属于同一个时间段。

流程：
  1. 扫描目录下所有 wav/flac，按 --mic0-key / --mic1-key 拆成两路并配对；
  2. 每个麦克风文件**独立**做帧同步、解调 CSI、载波裁剪（各自时钟互不依赖）；
  3. 每个麦克风**独立**留一空车标定（用该麦克风自己的空车文件）；
  4. 每个麦克风用各自基线独立跑完整 CPDDetector 状态机；
  5. 结果 OR：任一个麦克风判定有人 → 该时间段判定为有人；判定时刻取最早。

命令行：
    python dual_mic_detect.py \
        --data-dir recordings/your_dual_dir \
        --mic0-key front_mic --mic1-key rear_mic \
        --probe probe18k.wav --probe-period 960 --hw-f-max 18000 \
        --json data/validation_output/your_dir_dual_results.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.acceptance import probe_from_wav
from core.audio import band_rms_per_frame, carrier_bins, estimate_csi, frame_offsets
from core.calibration import build_profile_from_stats, collect_frame_stats
from core.config import DetectorConfig
from core.detector import CPDDetector

DEFAULT_MIN_DECISION_FRAMES = 150  # ≈15 s 可用数据，与 core.acceptance 一致
_MIC_PLACEHOLDER = "@MIC@"


# ---------------------------------------------------------------------------
# 音频读取（ffmpeg 解码，兼容 flac/wav）
# ---------------------------------------------------------------------------

def _ffprobe(path: Path) -> tuple[int, int]:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=channels,sample_rate", "-of", "json", str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    stream = json.loads(out)["streams"][0]
    return int(stream["channels"]), int(stream["sample_rate"])


def load_mono(path: Path, target_fs: int) -> np.ndarray:
    """用 ffmpeg 解码音频为 float64 单声道（多声道则取第 0 声道）。"""
    _, native_fs = _ffprobe(path)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if target_fs != native_fs:
        cmd += ["-ar", str(target_fs)]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    data = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    # ffmpeg 对单声道输出就是连续采样；多声道时取第 0 声道
    nch, _ = _ffprobe(path)
    if nch > 1:
        data = data.reshape(-1, nch)[:, 0]
    return data


# ---------------------------------------------------------------------------
# 单文件（单麦）-> CSI
# ---------------------------------------------------------------------------

def load_csi_mono(
    path: Path,
    probe,
    carriers: np.ndarray,
    min_match_ratio: float = 9.0,
    min_ratio: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """读取一个单声道文件，返回 (|CFR|, 帧时间, 带内 RMS, meta)。"""
    x = load_mono(path, int(probe.fs))
    starts, sync = frame_offsets(x, probe, min_ratio=min_ratio)
    if starts.size < 2 or sync["match_ratio"] < min_match_ratio:
        raise RuntimeError(
            f"{path.name}: 探测音同步失败（匹配质量 {sync['match_ratio']:.1f}，"
            f"阈值 {min_match_ratio:g}）"
        )
    cfr, used = estimate_csi(x, probe, carriers, starts=starts)
    amp = np.abs(cfr)
    times = used / float(probe.fs)
    b_rms = band_rms_per_frame(x, probe, used)
    meta = {
        "path": str(path),
        "frames": int(used.size),
        "carriers": int(carriers.size),
        "csi_fs": float(probe.csi_fs),
        "duration_s": round(float(times[-1]) if times.size else 0.0, 2),
        "sync": sync,
    }
    return amp, times, b_rms, meta


# ---------------------------------------------------------------------------
# 文件名配对
# ---------------------------------------------------------------------------

def pair_files(files: list[Path], mic0_key: str, mic1_key: str) -> tuple[dict[str, dict], list[str]]:
    """按麦克风标识拆成两路并配对，返回 (pairs, 未配对文件)。

    ``pairs`` 的键是「去掉麦克风标识后的剩余部分」（代表一个时间段），
    值是 ``{0: mic0路径, 1: mic1路径}``。只有两路都齐全的键才保留。
    """
    buckets: dict[str, dict] = {}
    for f in files:
        stem = f.stem
        if mic0_key in stem:
            mic, base = 0, stem.replace(mic0_key, _MIC_PLACEHOLDER)
        elif mic1_key in stem:
            mic, base = 1, stem.replace(mic1_key, _MIC_PLACEHOLDER)
        else:
            continue
        buckets.setdefault(base, {})[mic] = f
    pairs = {k: v for k, v in buckets.items() if 0 in v and 1 in v}
    unpaired = [
        f.name for k, v in buckets.items() if 0 not in v or 1 not in v for f in v.values()
    ]
    return pairs, unpaired


# ---------------------------------------------------------------------------
# 每麦独立重放 + 结果 OR
# ---------------------------------------------------------------------------

def replay_dual(records_list: list[list[dict]], profiles: list[dict], cfg: DetectorConfig) -> dict:
    """每个麦克风用各自基线独立重放 CPDDetector，再对结果取 OR。

    两个麦克风各自独立推进状态机（各自帧同步、各自时间轴），互不依赖。
    融合语义：presence = mic0 OR mic1；presence_at 取最早判定的那个。
    """
    per_mic_presence: list[bool] = []
    per_mic_presence_at: list[float | None] = []
    per_mic_alarm_at: list[float | None] = []
    for records, profile in zip(records_list, profiles):
        det = CPDDetector(cfg, background=profile)
        p_at = None
        a_at = None
        for rec in records:
            snap = det.update(float(rec["t"]), rec["motion"], rec["peak"])
            if snap["presence"] and p_at is None:
                p_at = float(rec["t"])
            if snap["alarm"] and a_at is None:
                a_at = float(rec["t"])
        per_mic_presence.append(bool(det.presence))
        per_mic_presence_at.append(p_at)
        per_mic_alarm_at.append(a_at)

    valid_p = [a for a in per_mic_presence_at if a is not None]
    valid_a = [a for a in per_mic_alarm_at if a is not None]
    return {
        "presence": bool(any(per_mic_presence)),
        "presence_at": min(valid_p) if valid_p else None,
        "alarm_at": min(valid_a) if valid_a else None,
        "per_mic_presence": per_mic_presence,
        "per_mic_presence_at": per_mic_presence_at,
        "per_mic_alarm_at": per_mic_alarm_at,
    }


# ---------------------------------------------------------------------------
# 文件名推断
# ---------------------------------------------------------------------------

def infer_position(name: str) -> str:
    m = re.search(r"(zhujia|fujia|zuohou|youhou|zhonghou|floor)", name, re.I)
    if not m:
        return ""
    return {"zhujia": "主驾", "fujia": "副驾", "zuohou": "左后",
            "youhou": "右后", "zhonghou": "中后", "floor": "后排地板"}.get(m.group(1).lower(), "")


def infer_scene(name: str) -> str:
    n = name.lower()
    if "empty" in n and "noise" in n:
        return "S2空舱抗干扰"
    if "empty" in n:
        return "S1空舱标定"
    if "infant" in n:
        return "S5弱呼吸极限"
    if "active" in n or "activate" in n:
        return "S4有人微动"
    if "quiet" in n or "man" in n:
        return "S3有人静止"
    return "未知场景"


def scan_audio(data_dir: Path) -> list[Path]:
    files = sorted(glob.glob(os.path.join(str(data_dir), "**", "*.wav"), recursive=True))
    files += sorted(glob.glob(os.path.join(str(data_dir), "**", "*.flac"), recursive=True))
    return [Path(f) for f in files]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="两个单声道文件配对 + 每麦独立检测 + 结果 OR"
    )
    ap.add_argument("--data-dir", required=True, help="成对单声道录音所在目录")
    ap.add_argument("--mic0-key", default="front_mic", help="麦克风0的文件名标识（默认 front_mic）")
    ap.add_argument("--mic1-key", default="rear_mic", help="麦克风1的文件名标识（默认 rear_mic）")
    ap.add_argument("--probe", default="probe18k.wav", help="探测音 WAV（录音时播放的那个）")
    ap.add_argument("--probe-period", type=int, default=960, help="探测周期采样数")
    ap.add_argument("--hw-f-max", type=float, default=18000, help="硬件 -3 dB 上限（Hz）")
    ap.add_argument("--empty-keyword", default="empty", help="空车文件名关键字")
    ap.add_argument("--min-sync-ratio", type=float, default=9.0,
                    help="帧同步匹配质量下限（默认 9.0，可设 0 放宽）")
    ap.add_argument("--min-duration", type=float, default=10.0, help="最短有效时长（秒）")
    ap.add_argument("--min-frames", type=int, default=DEFAULT_MIN_DECISION_FRAMES)
    ap.add_argument("--json", help="逐文件结果写入该 JSON 文件")
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"目录不存在: {data_dir}")
        return 1

    probe_path = ROOT / args.probe
    if not probe_path.exists():
        probe_path = Path(args.probe)
    probe = probe_from_wav(probe_path, args.probe_period, args.hw_f_max)
    carriers = carrier_bins(probe)
    cfg = DetectorConfig(use_dispersion_gate=False)

    files = scan_audio(data_dir)
    if not files:
        print(f"{data_dir} 下没有 wav/flac")
        return 1
    pairs, unpaired = pair_files(files, args.mic0_key, args.mic1_key)

    print(f"探测音: {probe_path}  周期 {probe.length} 采样  CSI {probe.csi_fs:.1f} Hz")
    print(f"载波带: {probe.band.describe() if probe.band else '默认'}  载波数 {carriers.size}")
    print(f"麦克风标识: mic0='{args.mic0_key}'  mic1='{args.mic1_key}'")
    print(f"配对 {len(pairs)} 段；未配对 {len(unpaired)} 个文件\n")

    # 第一步：对每对文件的每个麦克风做一次特征提取
    per_pair: dict[str, dict] = {}
    excluded: list[str] = []
    for base, pair in sorted(pairs.items()):
        stats_list = []
        ok = True
        for mic in (0, 1):
            f = pair[mic]
            try:
                amp, times, b_rms, meta = load_csi_mono(
                    f, probe, carriers, min_match_ratio=args.min_sync_ratio
                )
            except (RuntimeError, subprocess.CalledProcessError) as exc:
                print(f"  [跳过] {f.name}: {exc}")
                excluded.append(f"{f.name}（解码/同步失败）")
                ok = False
                break
            if meta["duration_s"] < args.min_duration:
                print(f"  [跳过] {f.name}: 时长 {meta['duration_s']} s < {args.min_duration} s")
                excluded.append(f"{f.name}（时长不足）")
                ok = False
                break
            st = collect_frame_stats(amp, times, meta["csi_fs"], cfg, band_rms=b_rms)
            if st["frames"] < args.min_frames:
                print(f"  [跳过] {f.name}: 判决帧 {st['frames']} < {args.min_frames}")
                excluded.append(f"{f.name}（判决帧不足）")
                ok = False
                break
            stats_list.append(st)
        if not ok:
            continue
        # 以配对后的公共名作为该时间段的名称（替换回 mic0 标识，便于阅读）
        disp_name = base.replace(_MIC_PLACEHOLDER, args.mic0_key)
        per_pair[base] = {
            "name": disp_name,
            "empty": args.empty_keyword in base,
            "stats": stats_list,  # [mic0 stats, mic1 stats]
        }

    empties = [b for b in per_pair if per_pair[b]["empty"]]
    if len(empties) < 2:
        print(f"空车录音不足 2 段（现有 {len(empties)}），无法留一标定")
        return 1

    # 第二步：留一标定 + 每麦独立检测 + 结果 OR
    n_mics = 2
    rows = []
    for base, entry in per_pair.items():
        calib_names = [b for b in empties if b != base]
        profiles = []
        for mic in range(n_mics):
            calib_mic = [per_pair[b]["stats"][mic] for b in calib_names]
            profiles.append(build_profile_from_stats(
                calib_mic, cfg=cfg,
                hw_f_max=probe.band.hw_f_max if probe.band else None,
                write=False,
            ))
        verdict = replay_dual(
            [entry["stats"][mic]["records"] for mic in range(n_mics)],
            profiles, cfg,
        )
        rows.append({
            "name": entry["name"],
            "empty": entry["empty"],
            "scene": infer_scene(entry["name"]),
            "position": infer_position(entry["name"]) if not entry["empty"] else "",
            "presence": verdict["presence"],
            "presence_at": verdict["presence_at"],
            "alarm_at": verdict["alarm_at"],
            "per_mic_presence": verdict["per_mic_presence"],
            "per_mic_presence_at": verdict["per_mic_presence_at"],
        })

    n_man = sum(1 for r in rows if not r["empty"])
    n_empty = sum(1 for r in rows if r["empty"])
    det = sum(1 for r in rows if not r["empty"] and r["presence"])
    fa = sum(1 for r in rows if r["empty"] and r["presence"])

    man_rows = [r for r in rows if not r["empty"]]
    ats = [r["presence_at"] for r in man_rows if r["presence_at"] is not None]
    mean_pres = round(float(np.mean(ats)), 2) if ats else None

    print("\n" + "=" * 64)
    print("双麦（结果 OR）逐时间段判定")
    print("=" * 64)
    for r in sorted(rows, key=lambda x: (not x["empty"], x["name"])):
        truth = "空舱" if r["empty"] else "有人"
        pred = "有人" if r["presence"] else "空舱"
        mark = "✓" if (r["presence"] != r["empty"]) else "✗"
        p_at = f"{r['presence_at']:.1f}s" if r["presence_at"] is not None else "  -  "
        per = "/".join("有人" if p else "空舱" for p in r["per_mic_presence"])
        print(f"  {r['name']:40s} {truth:>4s} → {pred:>4s}{mark}  "
              f"判定={p_at:>6s}  单麦[{per}]")

    print("\n" + "=" * 64)
    print("汇总（结果 OR）")
    print("=" * 64)
    print(f"  有人检出  {det}/{n_man} = {det/max(n_man,1)*100:.1f}%"
          f"   平均判定 {mean_pres if mean_pres is not None else '—'} s")
    print(f"  空舱误报  {fa}/{n_empty} = {fa/max(n_empty,1)*100:.1f}%")
    acc = (det + (n_empty - fa)) / max(n_man + n_empty, 1)
    print(f"  准确率    {acc*100:.1f}%")

    print("\n" + "=" * 64)
    print("单麦 vs 双麦 OR 对照（有人检出率）")
    print("=" * 64)
    for mic, label in ((0, "mic0"), (1, "mic1")):
        d = sum(1 for r in rows if not r["empty"] and r["per_mic_presence"][mic])
        f = sum(1 for r in rows if r["empty"] and r["per_mic_presence"][mic])
        print(f"  {label} 单独 : 检出 {d}/{n_man} = {d/max(n_man,1)*100:.1f}%"
              f"  误报 {f}/{n_empty} = {f/max(n_empty,1)*100:.1f}%")
    print(f"  双麦 OR   : 检出 {det}/{n_man} = {det/max(n_man,1)*100:.1f}%"
          f"  误报 {fa}/{n_empty} = {fa/max(n_empty,1)*100:.1f}%")

    if unpaired:
        print(f"\n未配对文件 {len(unpaired)} 个（无法配对，已忽略）:")
        for u in unpaired:
            print(f"  - {u}")
    if excluded:
        print(f"\n已排除 {len(excluded)} 个文件（数据不足）")
        for e in excluded:
            print(f"  - {e}")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "data_dir": str(data_dir),
            "mic0_key": args.mic0_key,
            "mic1_key": args.mic1_key,
            "n_mics": n_mics,
            "summary": {
                "n_man": n_man, "n_empty": n_empty,
                "detected": det, "false_alarm": fa,
                "detection_rate": round(det / max(n_man, 1), 4),
                "false_alarm_rate": round(fa / max(n_empty, 1), 4),
                "accuracy": round(acc, 4),
                "mean_presence_at": mean_pres,
            },
            "results": rows,
            "unpaired": unpaired,
            "excluded": excluded,
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n逐文件结果已写入 {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

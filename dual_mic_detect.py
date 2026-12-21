# -*- coding: utf-8 -*-
"""双麦克风 + 双扬声器（同音频）活体检测：每麦独立检测 + 证据 OR。

============================================================
这是一个**新增**的独立检测程序，不改动任何现有检测代码（core.* 原样复用）。
它与单麦检测（core.acceptance / run_validation.py）的唯一区别在音频前端与融合层：

  1. 读取**双声道**录音（每个声道对应一个麦克风，ffmpeg 解码，支持 flac/wav）；
  2. 两个麦克风共享同一块声卡时钟，因此共用一次帧同步（用合并信号定位探测音周期）；
  3. 每个麦克风**独立**解调 CSI、独立载波裁剪、独立留一空车标定；
  4. 每个麦克风用各自的基线独立跑完整 CPDDetector 状态机；
  5. 融合层对 presence / alarm 取 **OR**：任一麦克风判定有人即判定有人，
     判定时刻取最早者。结果同时保留每个麦克风单独的表现，方便对比
     「单麦 vs 双麦 OR」的检出率与判定时长增益。

命令行（对齐 run_validation.py 风格）：
    python dual_mic_detect.py \
        --data-dir recordings/your_dual_mic_dir \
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


# ---------------------------------------------------------------------------
# 多声道音频读取（ffmpeg 解码，不做下混）
# ---------------------------------------------------------------------------

def _ffprobe(path: Path) -> tuple[int, int]:
    """返回 (声道数, 采样率)。"""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=channels,sample_rate", "-of", "json", str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    info = json.loads(out)
    stream = info["streams"][0]
    return int(stream["channels"]), int(stream["sample_rate"])


def load_multichannel(path: Path, target_fs: int | None = None) -> tuple[np.ndarray, int]:
    """解码成 float64 多声道数组 (n_samples, n_channels)，可选重采样。

    直接用 ffmpeg 输出原始 float32 交错采样，再按声道 reshape —— 与
    ``core.audio.read_wav`` 的区别是**不下混**，保留每个麦克风的独立声道。
    """
    nch, native_fs = _ffprobe(path)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if target_fs is not None and target_fs != native_fs:
        cmd += ["-ar", str(target_fs)]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    data = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    data = data.reshape(-1, nch)
    return data, (target_fs or native_fs)


# ---------------------------------------------------------------------------
# 双声道 -> 每麦 CSI
# ---------------------------------------------------------------------------

def load_csi_dual(
    path: Path,
    probe,
    carriers: np.ndarray | None = None,
    min_match_ratio: float = 9.0,
    min_ratio: float = 0.2,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, dict]:
    """读取双声道录音，返回 (每麦 |CFR| 列表, 每麦带内 RMS, 帧时间, meta)。

    帧同步只用一次：两个麦克风同一块声卡（同晶振），帧栅格天然对齐，因此用
    合并信号定位探测周期，两个声道共用同一组 starts，保证时间轴严格一致。
    """
    x, fs = load_multichannel(path, target_fs=int(probe.fs))
    if x.shape[1] < 2:
        raise RuntimeError(
            f"{path.name}: 录音只有 {x.shape[1]} 声道，双麦检测需要双声道；"
            "单麦录音请用 run_validation.py"
        )

    carriers = carrier_bins(probe) if carriers is None else np.asarray(carriers, dtype=float)

    # 帧同步用合并能量（两个麦共享时钟，合并后匹配峰更稳）
    mono = x.mean(axis=1)
    starts, sync = frame_offsets(mono, probe, min_ratio=min_ratio)
    if starts.size < 2 or sync["match_ratio"] < min_match_ratio:
        raise RuntimeError(
            f"{path.name}: 探测音同步失败（匹配质量 {sync['match_ratio']:.1f}，"
            f"阈值 {min_match_ratio:g}）"
        )

    amps: list[np.ndarray] = []
    band_rms: list[np.ndarray] = []
    used = None
    for ch in range(x.shape[1]):
        cfr, used = estimate_csi(x[:, ch], probe, carriers, starts=starts)
        amps.append(np.abs(cfr))
        band_rms.append(band_rms_per_frame(x[:, ch], probe, used))

    times = used / float(probe.fs)
    meta = {
        "path": str(path),
        "fs": fs,
        "channels": x.shape[1],
        "frames": int(used.size),
        "carriers": int(carriers.size),
        "csi_fs": float(probe.csi_fs),
        "duration_s": round(float(times[-1]) if times.size else 0.0, 2),
        "sync": sync,
    }
    return amps, band_rms, times, meta


# ---------------------------------------------------------------------------
# 双麦重放 + 证据 OR 融合
# ---------------------------------------------------------------------------

def replay_dual(
    records_list: list[list[dict]],
    profiles: list[dict],
    cfg: DetectorConfig,
) -> dict:
    """每个麦克风用各自基线独立重放 CPDDetector，再对 presence/alarm 取 OR。

    ``records_list`` 是 [mic0 的 records, mic1 的 records]；两个列表逐帧对齐
    （共享帧栅格，判决帧位置一致）。融合语义：
        presence = mic0.presence OR mic1.presence（任一麦判定有人即有人）
        presence_at = 最早的那个判定时刻
    同时返回每个麦克风单独的表现，供对比。
    """
    n_mics = len(records_list)
    dets = [CPDDetector(cfg, background=profiles[ch]) for ch in range(n_mics)]

    per_mic_presence_at = [None] * n_mics
    per_mic_alarm_at = [None] * n_mics
    per_mic_presence = [False] * n_mics
    fused_presence_at = None
    fused_alarm_at = None

    n = min(len(r) for r in records_list)
    for i in range(n):
        snaps = []
        for ch in range(n_mics):
            rec = records_list[ch][i]
            snap = dets[ch].update(float(rec["t"]), rec["motion"], rec["peak"])
            snaps.append(snap)
            if snap["presence"] and per_mic_presence_at[ch] is None:
                per_mic_presence_at[ch] = float(rec["t"])
            if snap["alarm"] and per_mic_alarm_at[ch] is None:
                per_mic_alarm_at[ch] = float(rec["t"])
        t = float(records_list[0][i]["t"])
        if any(s["presence"] for s in snaps) and fused_presence_at is None:
            fused_presence_at = t
        if any(s["alarm"] for s in snaps) and fused_alarm_at is None:
            fused_alarm_at = t

    for ch in range(n_mics):
        per_mic_presence[ch] = dets[ch].presence

    return {
        "presence": bool(any(per_mic_presence)),
        "presence_at": fused_presence_at,
        "alarm_at": fused_alarm_at,
        "per_mic_presence": per_mic_presence,
        "per_mic_presence_at": per_mic_presence_at,
        "per_mic_alarm_at": per_mic_alarm_at,
        "frames": n,
    }


# ---------------------------------------------------------------------------
# 文件名推断（复用 run_validation.py 的逻辑）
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
    ap = argparse.ArgumentParser(description="双麦克风+双扬声器（同音频）每麦独立检测 + 证据 OR")
    ap.add_argument("--data-dir", required=True, help="双声道录音目录")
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
    print(f"探测音: {probe_path}  周期 {probe.length} 采样  CSI {probe.csi_fs:.1f} Hz")
    print(f"载波带: {probe.band.describe() if probe.band else '默认'}  载波数 {carriers.size}")
    print(f"录音 {len(files)} 段\n")

    # 第一步：对每个文件提取每个麦克风的逐判决帧统计（只做一次特征提取）
    per_file: dict[str, dict] = {}
    excluded: list[str] = []
    for f in files:
        name = f.name
        try:
            amps, b_rms, times, meta = load_csi_dual(
                f, probe, carriers, min_match_ratio=args.min_sync_ratio
            )
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"  [跳过] {name}: {exc}")
            excluded.append(f"{name}（解码/同步失败）")
            continue
        if meta["duration_s"] < args.min_duration:
            print(f"  [跳过] {name}: 时长 {meta['duration_s']} s < {args.min_duration} s")
            excluded.append(f"{name}（时长不足）")
            continue
        stats_list = []
        ok = True
        for ch in range(meta["channels"]):
            st = collect_frame_stats(
                amps[ch], times, meta["csi_fs"], cfg, band_rms=b_rms[ch]
            )
            if st["frames"] < args.min_frames:
                print(f"  [跳过] {name}: 麦克风{ch} 判决帧 {st['frames']} < {args.min_frames}")
                excluded.append(f"{name}（判决帧不足）")
                ok = False
                break
            stats_list.append(st)
        if not ok:
            continue
        per_file[name] = {
            "empty": args.empty_keyword in name,
            "stats": stats_list,          # [mic0 stats, mic1 stats]
            "meta": meta,
        }

    empties = [n for n in per_file if per_file[n]["empty"]]
    if len(empties) < 2:
        print(f"空车录音不足 2 段（现有 {len(empties)}），无法留一标定")
        return 1

    # 第二步：留一标定 + 每麦独立检测 + 证据 OR
    n_mics = len(per_file[empties[0]]["stats"])
    rows = []
    for name, entry in per_file.items():
        calib_names = [n for n in empties if n != name]
        profiles = []
        for ch in range(n_mics):
            calib_ch = [per_file[n]["stats"][ch] for n in calib_names]
            profiles.append(build_profile_from_stats(
                calib_ch, cfg=cfg,
                hw_f_max=probe.band.hw_f_max if probe.band else None,
                write=False,
            ))
        verdict = replay_dual(
            [entry["stats"][ch]["records"] for ch in range(n_mics)],
            profiles, cfg,
        )
        rows.append({
            "name": name,
            "empty": entry["empty"],
            "scene": infer_scene(name),
            "position": infer_position(name) if not entry["empty"] else "",
            # 融合（双麦 OR）
            "presence": verdict["presence"],
            "presence_at": verdict["presence_at"],
            "alarm_at": verdict["alarm_at"],
            # 每个麦克风单独表现
            "per_mic_presence": verdict["per_mic_presence"],
            "per_mic_presence_at": verdict["per_mic_presence_at"],
            "per_mic_alarm_at": verdict["per_mic_alarm_at"],
            "frames": verdict["frames"],
        })

    # 汇总
    n_man = sum(1 for r in rows if not r["empty"])
    n_empty = sum(1 for r in rows if r["empty"])
    det = sum(1 for r in rows if not r["empty"] and r["presence"])
    fa = sum(1 for r in rows if r["empty"] and r["presence"])

    def _stats(subset):
        ats = [r["presence_at"] for r in subset if r["presence_at"] is not None]
        return (len(ats), round(float(np.mean(ats)), 2) if ats else None)

    man_rows = [r for r in rows if not r["empty"]]
    n_det, mean_pres = _stats(man_rows)

    print("\n" + "=" * 62)
    print("双麦（证据 OR）逐文件判定")
    print("=" * 62)
    for r in sorted(rows, key=lambda x: (not x["empty"], x["name"])):
        truth = "空舱" if r["empty"] else "有人"
        pred = "有人" if r["presence"] else "空舱"
        mark = "✓" if (r["presence"] != r["empty"]) else "✗"
        p_at = f"{r['presence_at']:.1f}s" if r["presence_at"] is not None else "  -  "
        per = "/".join("有人" if p else "空舱" for p in r["per_mic_presence"])
        print(f"  {r['name']:34s} {truth:>4s} → {pred:>4s}{mark}  "
              f"presence_at={p_at:>6s}  单麦[{per}]")

    print("\n" + "=" * 62)
    print("汇总（双麦 OR）")
    print("=" * 62)
    print(f"  有人检出  {det}/{n_man} = {det/max(n_man,1)*100:.1f}%"
          f"   平均判定 {mean_pres if mean_pres is not None else '—'} s")
    print(f"  空舱误报  {fa}/{n_empty} = {fa/max(n_empty,1)*100:.1f}%")
    acc = (det + (n_empty - fa)) / max(n_man + n_empty, 1)
    print(f"  准确率    {acc*100:.1f}%")

    # 单麦对照：看双麦 OR 带来的增益
    print("\n" + "=" * 62)
    print("单麦 vs 双麦 OR 对照（有人检出率）")
    print("=" * 62)
    for ch in range(n_mics):
        det_ch = sum(1 for r in rows if not r["empty"] and r["per_mic_presence"][ch])
        fa_ch = sum(1 for r in rows if r["empty"] and r["per_mic_presence"][ch])
        print(f"  麦克风{ch} 单独: 检出 {det_ch}/{n_man} = {det_ch/max(n_man,1)*100:.1f}%"
              f"  误报 {fa_ch}/{n_empty} = {fa_ch/max(n_empty,1)*100:.1f}%")
    print(f"  双麦 OR     : 检出 {det}/{n_man} = {det/max(n_man,1)*100:.1f}%"
          f"  误报 {fa}/{n_empty} = {fa/max(n_empty,1)*100:.1f}%")

    if excluded:
        print(f"\n已排除 {len(excluded)} 个录音（不计入统计）")
        for e in excluded:
            print(f"  - {e}")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "data_dir": str(data_dir),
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
            "excluded": excluded,
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n逐文件结果已写入 {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

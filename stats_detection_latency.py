#!/usr/bin/env python3
"""统计 recordings/youqian_zuohou_dual 各录音“判定有人/空舱”所需时长。

判定时长的语义（重要）
-----------------------
系统只有“判定有人”是显式动作：
  * presence_at —— 首次锁存存在（presence=True）的时刻，自 t=0 起算；
  * alarm_at   —— 首次告警的时刻（受 10 s 端到端预算约束，通常 ≈10 s）。

“判定空舱”是隐式的：系统从头到尾只“不报有人”，没有一个显式的“确认无人”
时刻。因此空舱录音的“判定空舱所需时长”按两种口径报告：
  * 正确判空（全程 presence=False）：判定空舱所需时长 = 观察满整段录音
    时长（系统看到最后都没报有人，才能下“无人”结论）；
  * 误报（presence=True）：记录首次误报时刻，此时判定失败。

流程
----
flac(48k 单声道) --ffmpeg--> wav --> load_csi --> collect_frame_stats
--> 留一空车标定（只用 empty/ 目录，排除被测文件自己）--> CPDDetector 逐帧重放
--> 记录 presence_at / alarm_at --> 分组汇总。

用法
----
    python3 stats_detection_latency.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.replay import load_csi
from core.acceptance import probe_from_wav
from core.calibration import build_profile_from_stats, collect_frame_stats
from core.config import DetectorConfig
from core.detector import CPDDetector

DATA_DIR = ROOT / "recordings" / "youqian_zuohou_dual"
PROBE_WAV = ROOT / "probe18k.wav"
PROBE_PERIOD = 960
HW_F_MAX = 18000
MIN_SYNC_RATIO = 0.0          # 放宽同步门（手机/近场录音有时钟漂移）
EMPTY_KEYWORD = "empty"
# 空车标定集：文件名含 "empty" 的所有录音（含 empty_noise/），与 run_validation 一致。
# 注意：标定集 <20 段会触发 CALIB_SMALL_SET_G_RULES=("max")，检出率骤降，
# 因此必须把 empty_noise 纳入标定凑够 >=20 段，才能用常规 ḡ 规则。


def flac_to_wav(flac: Path, wav: Path) -> None:
    """用 ffmpeg 把 flac 解成 16-bit PCM 单声道 wav（read_wav 只认 RIFF/WAV）。"""
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(flac),
         "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(wav)],
        check=True,
    )


def infer_scene(name: str) -> str:
    n = name.lower()
    if "empty" in n and "noise" in n:
        return "S2空舱抗干扰"
    if "empty" in n:
        return "S1空舱标定"
    if "activate" in n or "active" in n:
        return "S4有人活动"
    if "quiet" in n or "man" in n:
        return "S3有人静止"
    return "未知"


def infer_position(name: str) -> str:
    import re
    m = re.search(r"(zhujia|fujia|zuohou|youhou|zhonghou)", name, re.I)
    if not m:
        return ""
    return {"zhujia": "主驾", "fujia": "副驾", "zuohou": "左后",
            "youhou": "右后", "zhonghou": "中后"}[m.group(1).lower()]


def main() -> int:
    probe = probe_from_wav(str(PROBE_WAV), PROBE_PERIOD, HW_F_MAX)
    cfg = DetectorConfig(use_dispersion_gate=False)

    flacs = sorted(DATA_DIR.rglob("*.flac"))
    if not flacs:
        print(f"未在 {DATA_DIR} 下找到 .flac")
        return 1

    print(f"录音目录: {DATA_DIR}")
    print(f"探测音: {PROBE_WAV}  hw_f_max={HW_F_MAX}  "
          f"{probe.band.describe() if probe.band else ''}")
    print(f"共 {len(flacs)} 段录音\n")

    # ---- 1. 逐个转 wav 并提取逐帧统计 ---------------------------------
    tmpdir = Path(tempfile.mkdtemp(prefix="latency_wav_"))
    stats_by_name: dict[str, dict] = {}
    meta_by_name: dict[str, dict] = {}
    excluded: list[str] = []
    try:
        for i, flac in enumerate(flacs, 1):
            name = flac.name
            wav = tmpdir / (flac.stem + ".wav")
            try:
                flac_to_wav(flac, wav)
                amp, times, meta = load_csi(
                    wav, probe=probe, min_match_ratio=MIN_SYNC_RATIO)
            except (subprocess.CalledProcessError, RuntimeError, ValueError) as exc:
                excluded.append(f"{name}（{exc}）")
                print(f"  [{i}/{len(flacs)}] 跳过 {name}: {exc}")
                continue
            b_rms = meta.pop("_band_rms", None)
            stats = collect_frame_stats(
                amp, times, float(meta["csi_fs"]), cfg, band_rms=b_rms)
            stats_by_name[name] = stats
            meta_by_name[name] = meta
            wav.unlink(missing_ok=True)
            print(f"  [{i}/{len(flacs)}] {name:36s} 判决帧 {stats['frames']:4d}  "
                  f"时长 {meta.get('duration_s', 0):.1f}s")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if len(stats_by_name) == 0:
        print("没有可用录音")
        return 1

    # 空车标定集（含 empty + empty_noise，排除被测文件自己）
    calib_names = sorted(n for n in stats_by_name if EMPTY_KEYWORD in n.lower())
    print(f"\n空车标定集（empty + empty_noise）: {len(calib_names)} 段")

    # ---- 2. 留一标定 + 逐帧重放，记录判定时刻 ------------------------
    rows = []
    for name, stats in stats_by_name.items():
        calib = [stats_by_name[n] for n in calib_names if n != name]
        if len(calib) < 2:
            print(f"  [跳过] {name}: 可用空车标定不足")
            continue
        profile = build_profile_from_stats(
            calib, cfg=cfg, hw_f_max=HW_F_MAX, write=False)

        det = CPDDetector(cfg, background=profile)
        presence_at = None
        alarm_at = None
        for rec in stats["records"]:
            snap = det.update(rec["t"], rec["motion"], rec["peak"])
            if snap["presence"] and presence_at is None:
                presence_at = float(rec["t"])
            if snap["alarm"] and alarm_at is None:
                alarm_at = float(rec["t"])

        empty = EMPTY_KEYWORD in name.lower()
        rows.append({
            "name": name,
            "empty": empty,
            "scene": infer_scene(name),
            "position": infer_position(name),
            "presence_at": presence_at,
            "alarm_at": alarm_at,
            "duration_s": round(float(stats["records"][-1]["t"]), 2) if stats["records"] else 0.0,
        })

    # ---- 3. 分组汇总 -------------------------------------------------
    empty_rows = [r for r in rows if r["empty"]]
    man_rows = [r for r in rows if not r["empty"]]

    def avg(vals):
        v = [x for x in vals if x is not None]
        return round(float(np.mean(v)), 2) if v else None

    print("\n" + "=" * 70)
    print("结果：判定时长（自 t=0 起算）")
    print("=" * 70)

    print(f"\n【有人组】{len(man_rows)} 段")
    detected = [r for r in man_rows if r["presence_at"] is not None]
    missed = [r for r in man_rows if r["presence_at"] is None]
    print(f"  检出 {len(detected)}/{len(man_rows)}  "
          f"({len(detected) / max(len(man_rows), 1) * 100:.1f}%)")
    print(f"  平均判定有人(presence_at): {avg([r['presence_at'] for r in detected])} s")
    print(f"  平均告警(alarm_at)       : {avg([r['alarm_at'] for r in detected])} s")
    if missed:
        print(f"  漏检 {len(missed)} 段: " + ", ".join(r["name"] for r in missed))

    # 按场景/位置细分有人组
    for scene in ("S3有人静止", "S4有人活动"):
        sub = [r for r in detected if r["scene"] == scene]
        if sub:
            print(f"    {scene}: 检出 {len(sub)} 段，平均 presence_at "
                  f"{avg([r['presence_at'] for r in sub])} s，"
                  f"平均 alarm_at {avg([r['alarm_at'] for r in sub])} s")
    pos_map = defaultdict(list)
    for r in detected:
        pos_map[r["position"] or "未知"].append(r["presence_at"])
    for pos in sorted(pos_map):
        print(f"    · {pos}: n={len(pos_map[pos])}，平均 presence_at "
              f"{avg(pos_map[pos])} s")

    print(f"\n【空舱组】{len(empty_rows)} 段")
    fa = [r for r in empty_rows if r["presence_at"] is not None]
    correct = [r for r in empty_rows if r["presence_at"] is None]
    print(f"  正确判空 {len(correct)}/{len(empty_rows)}  "
          f"（误报 {len(fa)}，误报率 {len(fa) / max(len(empty_rows), 1) * 100:.1f}%）")
    if correct:
        print(f"  正确判空的观测时长（= 观察满整段仍无人）: 平均 "
              f"{avg([r['duration_s'] for r in correct])} s")
    if fa:
        print(f"  误报时刻: " + ", ".join(
            f"{r['name']}@{r['presence_at']}s" for r in fa))

    # ---- 4. 逐文件明细 -------------------------------------------------
    print("\n" + "=" * 70)
    print("逐文件明细")
    print("=" * 70)
    print(f"{'文件':38s}{'场景':12s}{'位置':6s}{'presence_at':>13s}{'alarm_at':>10s}{'时长':>8s}")
    for r in sorted(rows, key=lambda x: (not x["empty"], x["scene"], x["name"])):
        p = "—" if r["presence_at"] is None else f"{r['presence_at']:.2f}s"
        a = "—" if r["alarm_at"] is None else f"{r['alarm_at']:.2f}s"
        print(f"{r['name']:38s}{r['scene']:12s}{r['position']:6s}"
              f"{p:>13s}{a:>10s}{r['duration_s']:7.1f}s")

    if excluded:
        print(f"\n已排除 {len(excluded)} 段（数据不可用）:")
        for e in excluded:
            print(f"  - {e}")

    # ---- 5. 保存逐文件判定时长，供绘图脚本复用 ------------------------
    out_json = ROOT / "data" / "validation_output" / "youqian_zuohou_dual_latency.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n逐文件判定时长已写入 {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

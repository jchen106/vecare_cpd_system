"""youhoudoor 18k_high 活体(存在)检测分析 + 可视化。

youhoudoor 录音探针匹配质量仅 6.2–8.5（低于默认 9），需放宽 min_match_ratio。
关键发现：空车标定的 ḡ 阈值是位置相关的 —— fujiadoor 阈值 0.658 用在
youhoudoor 上会漏报，用 youhoudoor 空车段重建的阈值 0.488 才正确。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import calibration as calib
from core.calibration import build_profile_from_stats, collect_frame_stats
from core.config import DetectorConfig, plan_band
from core.pipeline import SASPipeline
from core.replay import load_csi, summarise

ROOT = Path("/workspace")
DATA = ROOT / "recordings_18k_high"
OUT = ROOT / "output_youhoudoor"
OUT.mkdir(exist_ok=True)

HW_F_MAX = 18000.0
MIN_MATCH = 6.0
band = plan_band(HW_F_MAX)
fuji_calib = calib.load_empty_calibration(band.n_carriers, source="wav")

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def group_of(name: str) -> str:
    if "empty" in name:
        return "空车"
    if "zhujia_quite" in name:
        return "有人·主驾静"
    if "zuohou_quite" in name:
        return "有人·左后静"
    if "zuohou" in name:
        return "有人·左后"
    return "其它"


def run_file(path: Path, background: dict | None, min_match: float = MIN_MATCH) -> dict:
    amp, times, meta = load_csi(path, hw_f_max=HW_F_MAX, min_match_ratio=min_match)
    b_rms = meta.pop("_band_rms", None)
    cfg = DetectorConfig(sensitivity=1.0)
    pipe = SASPipeline(cfg, fs=float(meta["csi_fs"]), background=background)
    frames = []
    for idx, (t, a) in enumerate(zip(times, amp)):
        br = float(b_rms[idx]) if b_rms is not None and idx < len(b_rms) else None
        frame = pipe.step(float(t), a, band_rms=br)
        if frame is not None:
            frames.append(frame)
    m = summarise(frames, meta)
    g = np.array([f["features"]["g_level"] for f in frames
                  if f["features"]["g_level"] is not None], dtype=float)
    mm = np.array([f["features"]["mod_motion"] for f in frames], dtype=float)
    t = np.array([f["t"] for f in frames], dtype=float)
    gl = np.array([f["features"]["g_level"] if f["features"]["g_level"] is not None else np.nan
                   for f in frames], dtype=float)
    bpm = np.array([f["state"]["bpm"] if f["state"]["bpm"] is not None else np.nan
                    for f in frames], dtype=float)
    presence = np.array([1.0 if f["state"]["presence"] else 0.0 for f in frames])
    motion = np.array([1.0 if f["state"]["motion_detected"] else 0.0 for f in frames])
    return {
        "name": path.stem,
        "group": group_of(path.stem),
        "detected": bool(m["detected"]),
        "presence_at": m["presence_at"],
        "alarm_at": m["alarm_at"],
        "alarm_reason": m["alarm_reason"],
        "bpm_median": m["bpm_median"],
        "motion_evidence_frames": m["motion_evidence_frames"],
        "match_ratio": float(meta["sync"]["match_ratio"]),
        "g_level": g,
        "mod_motion": mm,
        "t": t,
        "g_level_ts": gl,
        "bpm": bpm,
        "presence": presence,
        "motion": motion,
    }


def build_youhou_calib(empty_names: list[str]) -> dict:
    stats_list = []
    for name in empty_names:
        amp, times, meta = load_csi(DATA / f"{name}.wav", hw_f_max=HW_F_MAX,
                                    min_match_ratio=MIN_MATCH)
        b_rms = meta.pop("_band_rms", None)
        st = collect_frame_stats(amp, times, float(meta["csi_fs"]),
                                 DetectorConfig(), band_rms=b_rms)
        stats_list.append(st)
    return build_profile_from_stats(
        stats_list, cfg=DetectorConfig(), hw_f_max=HW_F_MAX,
        duration_s=sum(len(s["energy"]) for s in stats_list) / 10.0,
        write=False,
    )


def _stats(rows: list[dict]) -> tuple[int, int, int, int, int, int]:
    empty = [r for r in rows if r["group"] == "空车"]
    man = [r for r in rows if r["group"] != "空车"]
    tp = sum(1 for r in man if r["detected"])
    tn = sum(1 for r in empty if not r["detected"])
    fp = sum(1 for r in empty if r["detected"])
    fn = sum(1 for r in man if not r["detected"])
    return len(empty), len(man), tp, tn, fp, fn


def main() -> None:
    files = sorted(DATA.glob("youhoudoor*.wav"))
    empty_names = sorted(p.stem for p in files if "empty" in p.stem)

    youhou_calib = build_youhou_calib(empty_names)
    th_you = youhou_calib["g_level_threshold"]
    th_fuji = fuji_calib["g_level_threshold"]

    rows = [run_file(p, youhou_calib) for p in files]   # 主结果：youhoudoor 自身标定
    rows.sort(key=lambda r: (r["group"] != "空车", r["name"]))
    empty = [r for r in rows if r["group"] == "空车"]
    man = [r for r in rows if r["group"] != "空车"]

    # fujiadoor 标定对比
    rows_f = [run_file(p, fuji_calib) for p in files]
    rows_f.sort(key=lambda r: (r["group"] != "空车", r["name"]))

    # ---------- 1. 检测结果总览（youhoudoor 标定） ----------
    fig, ax = plt.subplots(figsize=(10, 5.4))
    y = np.arange(len(rows))
    colors = ["#c62828" if r["detected"] else "#2e7d32" for r in rows]
    ax.barh(y, [1] * len(rows), color=colors, height=0.62, alpha=0.9)
    for yi, r in zip(y, rows):
        label = "检出" if r["detected"] else "未检出"
        extra = f"  告警@{r['alarm_at']:.1f}s" if r["alarm_at"] else ""
        bpm = f"  BPM {r['bpm_median']:.1f}" if r["bpm_median"] else ""
        ax.text(0.51, yi, f"{label}{extra}{bpm}", va="center", fontsize=8.5,
                color="#111" if r["detected"] else "#fff")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['name']}  [{r['group']}]  (同步{r['match_ratio']:.1f})"
                        for r in rows], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_xlabel(f"红色=检测到有人 · 绿色=未检出（空车）    空车 {len(empty)} 段 / 有人 {len(man)} 段",
                  fontsize=9)
    ax.set_title("youhoudoor 18k_high 检测结果（youhoudoor 空车标定 · 放宽同步门槛6.0）",
                 fontsize=12, weight="bold")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "01_detection_summary.png", dpi=130)
    plt.close(fig)

    # ---------- 2. 判别特征分布（双阈值对比） ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    groups = empty + man
    pos = list(range(len(groups)))
    parts = ax.violinplot([r["g_level"] for r in groups], positions=pos,
                          showmedians=True, widths=0.8)
    for pc, r in zip(parts["bodies"], groups):
        pc.set_facecolor("#2e7d32" if r["group"] == "空车" else "#c62828")
        pc.set_alpha(0.55)
    ax.set_xticks(pos)
    ax.set_xticklabels([r["name"].replace("youhoudoor_", "") for r in groups],
                       rotation=90, fontsize=6.5)
    ax.axhline(th_you, color="#2e7d32", ls="--", lw=1.4, label=f"youhoudoor 阈值 {th_you:.3f}")
    ax.axhline(th_fuji, color="#e65100", ls=":", lw=1.4, label=f"fujiadoor 阈值 {th_fuji:.3f}")
    ax.set_ylabel("g_level  ḡ")
    ax.set_title("运动判别主特征 ḡ（位置相关阈值）", fontsize=11, weight="bold")
    ax.legend(fontsize=8)
    ax = axes[1]
    parts = ax.violinplot([r["mod_motion"] for r in groups], positions=pos,
                          showmedians=True, widths=0.8)
    for pc, r in zip(parts["bodies"], groups):
        pc.set_facecolor("#2e7d32" if r["group"] == "空车" else "#c62828")
        pc.set_alpha(0.55)
    ax.set_xticks(pos)
    ax.set_xticklabels([r["name"].replace("youhoudoor_", "") for r in groups],
                       rotation=90, fontsize=6.5)
    ax.set_ylabel("mod_motion")
    ax.set_title("运动互补特征 mod_motion", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "02_feature_discrimination.png", dpi=130)
    plt.close(fig)

    # ---------- 3. 时间线对比（youhoudoor 标定） ----------
    pick_empty = empty[0]
    pick_man = next((r for r in man if r["group"] == "有人·左后静" and r["detected"]), man[0])
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True)
    for ax, r, title in [
        (axes[0], pick_empty, f"空车：{pick_empty['name']}（同步{r['match_ratio']:.1f}，应无检出）"),
        (axes[1], pick_man, f"有人：{pick_man['name']}（同步{r['match_ratio']:.1f}，应检出）"),
    ]:
        ax.plot(r["t"], r["g_level_ts"], color="#1565c0", lw=1.2, label="g_level ḡ")
        ax.axhline(th_you, color="#2e7d32", ls="--", lw=1.2, alpha=0.9,
                   label=f"youhoudoor阈值 {th_you:.3f}")
        ax.axhline(th_fuji, color="#e65100", ls=":", lw=1.2, alpha=0.9,
                   label=f"fujiadoor阈值 {th_fuji:.3f}")
        ax.fill_between(r["t"], 0, 1, where=r["presence"].astype(bool),
                        color="#c62828", alpha=0.18, label="存在锁存")
        ax.fill_between(r["t"], 0, 1, where=r["motion"].astype(bool),
                        color="#f9a825", alpha=0.25, label="运动证据")
        ax.set_ylim(0, max(1.1, float(np.nanmax(r["g_level_ts"])) * 1.05))
        ax.set_title(title, fontsize=11, weight="bold")
        ax.set_ylabel("g_level ḡ")
        ax2 = ax.twinx()
        if np.isfinite(r["bpm"]).any():
            ax2.plot(r["t"], r["bpm"], color="#6a1b9a", lw=1.4, alpha=0.9, label="BPM")
            ax2.set_ylabel("BPM", color="#6a1b9a")
            ax2.tick_params(axis="y", colors="#6a1b9a")
        else:
            ax2.set_yticks([])
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.5, ncol=2)
        if r["alarm_at"]:
            ax.axvline(r["alarm_at"], color="#c62828", lw=1.6)
            ax.text(r["alarm_at"] + 0.3, 0.85, f"告警 {r['alarm_at']:.1f}s",
                    color="#c62828", fontsize=9, weight="bold")
    axes[-1].set_xlabel("时间 (s)")
    fig.tight_layout()
    fig.savefig(OUT / "03_timeline_comparison.png", dpi=130)
    plt.close(fig)

    # ---------- 4. 阈值位置相关性对比 ----------
    fig, ax = plt.subplots(figsize=(7, 4.4))
    labels = ["fujiadoor\n(5 段空车)", "youhoudoor\n(3 段空车)"]
    vals = [th_fuji, th_you]
    bars = ax.bar(labels, vals, color=["#e65100", "#2e7d32"], width=0.5, alpha=0.9)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                ha="center", fontsize=11, weight="bold")
    ax.set_ylabel("空车标定 ḡ 阈值")
    ax.set_title("空车 ḡ 阈值的位置相关性", fontsize=12, weight="bold")
    ax.set_ylim(0, max(vals) * 1.25)
    fig.tight_layout()
    fig.savefig(OUT / "04_threshold_position.png", dpi=130)
    plt.close(fig)

    # ---------- 汇总 ----------
    print(f"{'文件':<36}{'组别':<12}{'判定':<8}{'存在@':<8}{'告警@':<8}{'BPM':<8}{'同步'}")
    print("-" * 92)
    for r in rows:
        bpm = f"{r['bpm_median']:.1f}" if r["bpm_median"] else "—"
        print(f"{r['name']:<36}{r['group']:<12}{('检出' if r['detected'] else '未检出'):<8}"
              f"{str(r['presence_at']):<8}{str(r['alarm_at']):<8}{bpm:<8}{r['match_ratio']:.1f}")

    ne, nm, tp, tn, fp, fn = _stats(rows)
    nef, nmf, tpf, tnf, fpf, fnf = _stats(rows_f)
    print("-" * 92)
    print(f"[youhoudoor 标定 {th_you:.3f}] 空车 {ne} 段：正确拒绝 {tn}，误报 {fp}；"
          f"有人 {nm} 段：检出 {tp}，漏报 {fn}  →  准确率 {(tp + tn)}/{len(rows)} = {(tp + tn) / len(rows) * 100:.1f}%")
    print(f"[fujiadoor 标定 {th_fuji:.3f}] 空车 {nef} 段：正确拒绝 {tnf}，误报 {fpf}；"
          f"有人 {nmf} 段：检出 {tpf}，漏报 {fnf}  →  准确率 {(tpf + tnf)}/{len(rows_f)} = {(tpf + tnf) / len(rows_f) * 100:.1f}%")
    missed = [r["name"] for r in rows_f if r["group"] != "空车" and not r["detected"]]
    if missed:
        print(f"fujiadoor 阈值漏报：{missed}")
    print(f"输出目录：{OUT}")


if __name__ == "__main__":
    main()

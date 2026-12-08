"""xiaopeng 18k 双扬声器数据 活体(存在)检测分析 + 可视化。

dual_ 前缀 = 前后双扬声器；dual_empty = 空舱（自标定），
dual_youhou/zhujia/zuohou = 右后/主驾/左后乘员。用 28 段空车自标定。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import calibration as calib
from core.config import plan_band
from core.replay import run_wav

ROOT = Path("/workspace")
DATA = ROOT / "recordings_xiaopeng"
OUT = ROOT / "output_xiaopeng"
OUT.mkdir(exist_ok=True)

HW_F_MAX = 18000.0
band = plan_band(HW_F_MAX)
calib = calib.load_empty_calibration(band.n_carriers, source="wav")

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def group_of(name: str) -> str:
    if "empty" in name:
        return "空车"
    if "youhou" in name:
        return "有人·右后"
    if "zhujia" in name:
        return "有人·主驾"
    if "zuohou" in name:
        return "有人·左后"
    return "其它"


def run_one(path: Path) -> dict:
    res = run_wav(path, hw_f_max=HW_F_MAX, background=calib, require_qc=False)
    frames = res["frames"]
    m = res["metrics"]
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
        "bpm_median": m["bpm_median"],
        "motion_evidence_frames": m["motion_evidence_frames"],
        "g_level": g,
        "mod_motion": mm,
        "t": t,
        "g_level_ts": gl,
        "bpm": bpm,
        "presence": presence,
        "motion": motion,
    }


def main() -> None:
    files = sorted(DATA.glob("dual_*.wav"))
    rows = [run_one(p) for p in files]
    rows.sort(key=lambda r: (r["group"] != "空车", r["group"], r["name"]))

    empty = [r for r in rows if r["group"] == "空车"]
    man = [r for r in rows if r["group"] != "空车"]
    th = calib["g_level_threshold"]

    # ---------- 1. 检测结果总览 ----------
    fig, ax = plt.subplots(figsize=(11, 12))
    y = np.arange(len(rows))
    colors = ["#c62828" if r["detected"] else "#2e7d32" for r in rows]
    ax.barh(y, [1] * len(rows), color=colors, height=0.6, alpha=0.9)
    for yi, r in zip(y, rows):
        label = "检出" if r["detected"] else "未检出"
        extra = f"  告警@{r['alarm_at']:.1f}s" if r["alarm_at"] else ""
        bpm = f"  BPM {r['bpm_median']:.1f}" if r["bpm_median"] else ""
        ax.text(0.51, yi, f"{label}{extra}{bpm}", va="center", fontsize=7.5,
                color="#111" if r["detected"] else "#fff")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['name']}  [{r['group']}]" for r in rows], fontsize=6.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_xlabel(f"红色=检测到有人 · 绿色=未检出（空车）    空车 {len(empty)} 段 / 有人 {len(man)} 段",
                  fontsize=9)
    ax.set_title("xiaopeng 双扬声器 检测结果（28 段空车自标定）", fontsize=12, weight="bold")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "01_detection_summary.png", dpi=130)
    plt.close(fig)

    # ---------- 2. 判别特征分布 ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    # 按组聚合
    order = ["空车", "有人·右后", "有人·主驾", "有人·左后"]
    grouped = {g: [r for r in rows if r["group"] == g] for g in order}
    ax = axes[0]
    positions = []
    labels = []
    gvals = []
    for i, g in enumerate(order):
        for j, r in enumerate(grouped[g]):
            positions.append(i * 2 + j * 0.1)
            labels.append(r["name"].replace("dual_", ""))
            gvals.append(r["g_level"])
    parts = ax.violinplot(gvals, positions=positions, showmedians=True, widths=0.12)
    for pc, g in zip(parts["bodies"], [r["group"] for g in order for r in grouped[g]]):
        pc.set_facecolor("#2e7d32" if g == "空车" else "#c62828")
        pc.set_alpha(0.5)
    ax.axhline(th, color="#1565c0", ls="--", lw=1.3, label=f"空车标定阈值 ḡ={th:.3f}")
    ax.set_xticks([i * 2 + 0.2 for i in range(len(order))])
    ax.set_xticklabels([f"{g}\n({len(grouped[g])}段)" for g in order], fontsize=9)
    ax.set_ylabel("g_level  ḡ")
    ax.set_title("运动判别主特征 ḡ（按乘员位置）", fontsize=11, weight="bold")
    ax.legend(fontsize=8)
    ax = axes[1]
    parts = ax.violinplot([r["mod_motion"] for g in order for r in grouped[g]],
                          positions=positions, showmedians=True, widths=0.12)
    for pc, g in zip(parts["bodies"], [r["group"] for g in order for r in grouped[g]]):
        pc.set_facecolor("#2e7d32" if g == "空车" else "#c62828")
        pc.set_alpha(0.5)
    ax.set_xticks([i * 2 + 0.2 for i in range(len(order))])
    ax.set_xticklabels([f"{g}\n({len(grouped[g])}段)" for g in order], fontsize=9)
    ax.set_ylabel("mod_motion")
    ax.set_title("运动互补特征 mod_motion", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "02_feature_discrimination.png", dpi=130)
    plt.close(fig)

    # ---------- 3. 时间线对比 ----------
    pick_empty = empty[0]
    pick_man = man[0]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True)
    for ax, r, title in [
        (axes[0], pick_empty, f"空车：{pick_empty['name']}（应无检出）"),
        (axes[1], pick_man, f"有人：{pick_man['name']}（应检出）"),
    ]:
        ax.plot(r["t"], r["g_level_ts"], color="#1565c0", lw=1.2, label="g_level ḡ")
        ax.axhline(th, color="#1565c0", ls="--", lw=1, alpha=0.7)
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
        ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8, ncol=3)
        if r["alarm_at"]:
            ax.axvline(r["alarm_at"], color="#c62828", lw=1.6)
            ax.text(r["alarm_at"] + 0.3, 0.85, f"告警 {r['alarm_at']:.1f}s",
                    color="#c62828", fontsize=9, weight="bold")
    axes[-1].set_xlabel("时间 (s)")
    fig.tight_layout()
    fig.savefig(OUT / "03_timeline_comparison.png", dpi=130)
    plt.close(fig)

    # ---------- 汇总 ----------
    print(f"{'组别':<10}{'段数':<6}{'检出':<6}{'未检出':<6}{'误报':<6}{'漏报':<6}")
    print("-" * 44)
    summary = {}
    for g in order:
        grp = [r for r in rows if r["group"] == g]
        n = len(grp)
        det = sum(1 for r in grp if r["detected"])
        if g == "空车":
            fp = det
            fn = 0
        else:
            fp = 0
            fn = n - det
        summary[g] = (n, det, fp, fn)
        print(f"{g:<10}{n:<6}{det:<6}{n - det:<6}{fp:<6}{fn:<6}")
    tp = sum(s[1] for g, s in summary.items() if g != "空车")
    tn = sum(s[0] - s[1] for g, s in summary.items() if g == "空车")
    total = len(rows)
    print("-" * 44)
    print(f"准确率 {(tp + tn)}/{total} = {(tp + tn) / total * 100:.1f}%"
          f"（TP={tp} TN={tn} FP={sum(s[2] for s in summary.values())} "
          f"FN={sum(s[3] for s in summary.values())}）")
    missed = [r["name"] for r in man if not r["detected"]]
    if missed:
        print(f"漏报：{missed}")
    fp_list = [r["name"] for r in empty if r["detected"]]
    if fp_list:
        print(f"误报：{fp_list}")
    print(f"输出目录：{OUT}")


if __name__ == "__main__":
    main()

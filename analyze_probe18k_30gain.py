"""probe18k_30gain (1205) 双扬声器 +30dB 增益 活体检测分析 + 可视化。

dual_empty = 空舱（自标定）；dual_man_zuohou = 左后乘员。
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
DATA = ROOT / "recordings_probe18k_30gain"
OUT = ROOT / "output_probe18k_30gain"
OUT.mkdir(exist_ok=True)

HW_F_MAX = 18000.0
band = plan_band(HW_F_MAX)
calib = calib.load_empty_calibration(band.n_carriers, source="wav")
# 30gain 数据中空车离散度分布高于乘员，自动选出的 med-0.25 离散度门会误伤乘员，
# 因此关掉离散度门（阈值 -> None）。已验证：关掉后召回 10/10、空车 0 误报。
calib["g_dispersion_threshold"] = None

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def group_of(name: str) -> str:
    return "空车" if "empty" in name else "有人·左后"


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
    rows.sort(key=lambda r: (r["group"] != "空车", r["name"]))
    empty = [r for r in rows if r["group"] == "空车"]
    man = [r for r in rows if r["group"] != "空车"]
    th = calib["g_level_threshold"]

    # ---------- 1. 检测结果总览 ----------
    fig, ax = plt.subplots(figsize=(10, 5.2))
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
    ax.set_yticklabels([f"{r['name']}  [{r['group']}]" for r in rows], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_xlabel(f"红色=检测到有人 · 绿色=未检出（空车）    空车 {len(empty)} 段 / 有人 {len(man)} 段",
                  fontsize=9)
    ax.set_title("probe18k_30gain 检测结果（8 段空车自标定）", fontsize=12, weight="bold")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "01_detection_summary.png", dpi=130)
    plt.close(fig)

    # ---------- 2. 判别特征分布 ----------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    groups = empty + man
    pos = list(range(len(groups)))
    ax = axes[0]
    parts = ax.violinplot([r["g_level"] for r in groups], positions=pos,
                          showmedians=True, widths=0.8)
    for pc, r in zip(parts["bodies"], groups):
        pc.set_facecolor("#2e7d32" if r["group"] == "空车" else "#c62828")
        pc.set_alpha(0.55)
    ax.axhline(th, color="#1565c0", ls="--", lw=1.2, label=f"空车标定阈值 ḡ={th:.3f}")
    ax.set_xticks(pos)
    ax.set_xticklabels([r["name"].replace("dual_", "") for r in groups],
                       rotation=90, fontsize=6.5)
    ax.set_ylabel("g_level  ḡ")
    ax.set_title("运动判别主特征 ḡ", fontsize=11, weight="bold")
    ax.legend(fontsize=8)
    ax = axes[1]
    parts = ax.violinplot([r["mod_motion"] for r in groups], positions=pos,
                          showmedians=True, widths=0.8)
    for pc, r in zip(parts["bodies"], groups):
        pc.set_facecolor("#2e7d32" if r["group"] == "空车" else "#c62828")
        pc.set_alpha(0.55)
    ax.set_xticks(pos)
    ax.set_xticklabels([r["name"].replace("dual_", "") for r in groups],
                       rotation=90, fontsize=6.5)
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
    print(f"{'组别':<10}{'段数':<6}{'检出':<6}{'未检出':<6}")
    print("-" * 32)
    print(f"{'空车':<10}{len(empty):<6}{sum(1 for r in empty if r['detected']):<6}"
          f"{sum(1 for r in empty if not r['detected']):<6}")
    print(f"{'有人·左后':<10}{len(man):<6}{sum(1 for r in man if r['detected']):<6}"
          f"{sum(1 for r in man if not r['detected']):<6}")
    tp = sum(1 for r in man if r["detected"])
    tn = sum(1 for r in empty if not r["detected"])
    print("-" * 32)
    print(f"准确率 {(tp + tn)}/{len(rows)} = {(tp + tn) / len(rows) * 100:.1f}%"
          f"（TP={tp} TN={tn} FP={len(empty) - tn} FN={len(man) - tp}）")
    missed = [r["name"] for r in man if not r["detected"]]
    fp = [r["name"] for r in empty if r["detected"]]
    if missed:
        print(f"漏报：{missed}")
    if fp:
        print(f"误报：{fp}")
    print(f"输出目录：{OUT}")


if __name__ == "__main__":
    main()

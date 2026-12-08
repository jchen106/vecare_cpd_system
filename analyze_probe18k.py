"""probe18k (1205) 双扬声器数据 活体检测分析 + 可视化。

dual_empty = 空舱；dual_man_youhou/zhujia/zuohou = 右后/主驾/左后乘员。
按用户要求，排除 dual_empty06/07/08/18/19/20（疑似污染）后用其余 16 段空车自标定，
再评估全部 51 段。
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
DATA = ROOT / "recordings_probe18k"
OUT = ROOT / "output_probe18k"
OUT.mkdir(exist_ok=True)

HW_F_MAX = 18000.0
band = plan_band(HW_F_MAX)
calib = calib.load_empty_calibration(band.n_carriers, source="wav")

EXCLUDED_EMPTY = {"dual_empty06", "dual_empty07", "dual_empty08",
                  "dual_empty18", "dual_empty19", "dual_empty20"}

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def group_of(name: str) -> str:
    if "empty" in name:
        return "空车(排除)" if name in EXCLUDED_EMPTY else "空车"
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

    clean_empty = [r for r in rows if r["group"] == "空车"]
    excl_empty = [r for r in rows if r["group"] == "空车(排除)"]
    man = [r for r in rows if r["group"] not in ("空车", "空车(排除)")]
    th = calib["g_level_threshold"]

    # ---------- 1. 检测结果总览 ----------
    fig, ax = plt.subplots(figsize=(11, 15))
    y = np.arange(len(rows))
    colors = []
    for r in rows:
        if r["group"] == "空车(排除)":
            colors.append("#9e9e9e")  # 灰色：排除的空车
        else:
            colors.append("#c62828" if r["detected"] else "#2e7d32")
    ax.barh(y, [1] * len(rows), color=colors, height=0.6, alpha=0.9)
    for yi, r in zip(y, rows):
        if r["group"] == "空车(排除)":
            label = "检出" if r["detected"] else "未检出"
            txt = f"排除·{label}"
        else:
            label = "检出" if r["detected"] else "未检出"
            extra = f"  告警@{r['alarm_at']:.1f}s" if r["alarm_at"] else ""
            bpm = f"  BPM {r['bpm_median']:.1f}" if r["bpm_median"] else ""
            txt = f"{label}{extra}{bpm}"
        ax.text(0.51, yi, txt, va="center", fontsize=7.5,
                color="#111" if (r["detected"] or r["group"] == "空车(排除)") else "#fff")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['name']}  [{r['group']}]" for r in rows], fontsize=6.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_xlabel(f"红=检出有人 · 绿=未检出 · 灰=排除的空车段    空车 {len(clean_empty)} / 排除 {len(excl_empty)} / 有人 {len(man)}",
                  fontsize=9)
    ax.set_title("probe18k (1205) 检测结果（16 段空车自标定）", fontsize=12, weight="bold")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "01_detection_summary.png", dpi=130)
    plt.close(fig)

    # ---------- 2. 判别特征分布 ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    order = ["空车", "空车(排除)", "有人·右后", "有人·主驾", "有人·左后"]
    grouped = {g: [r for r in rows if r["group"] == g] for g in order}
    positions, labels, gvals, mmvals, gcols = [], [], [], [], []
    for i, g in enumerate(order):
        for j, r in enumerate(grouped[g]):
            positions.append(i * 2 + j * 0.1)
            gvals.append(r["g_level"])
            mmvals.append(r["mod_motion"])
            if g == "空车":
                gcols.append("#2e7d32")
            elif g == "空车(排除)":
                gcols.append("#9e9e9e")
            else:
                gcols.append("#c62828")
    ax = axes[0]
    parts = ax.violinplot(gvals, positions=positions, showmedians=True, widths=0.12)
    for pc, c in zip(parts["bodies"], gcols):
        pc.set_facecolor(c)
        pc.set_alpha(0.5)
    ax.axhline(th, color="#1565c0", ls="--", lw=1.3, label=f"空车标定阈值 ḡ={th:.3f}")
    ax.set_xticks([i * 2 + 0.3 for i in range(len(order))])
    ax.set_xticklabels([f"{g}\n({len(grouped[g])}段)" for g in order], fontsize=8)
    ax.set_ylabel("g_level  ḡ")
    ax.set_title("运动判别主特征 ḡ（按位置/排除段）", fontsize=11, weight="bold")
    ax.legend(fontsize=8)
    ax = axes[1]
    parts = ax.violinplot(mmvals, positions=positions, showmedians=True, widths=0.12)
    for pc, c in zip(parts["bodies"], gcols):
        pc.set_facecolor(c)
        pc.set_alpha(0.5)
    ax.set_xticks([i * 2 + 0.3 for i in range(len(order))])
    ax.set_xticklabels([f"{g}\n({len(grouped[g])}段)" for g in order], fontsize=8)
    ax.set_ylabel("mod_motion")
    ax.set_title("运动互补特征 mod_motion", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "02_feature_discrimination.png", dpi=130)
    plt.close(fig)

    # ---------- 3. 时间线对比 ----------
    pick_empty = clean_empty[0]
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
    def grp_stats(rr):
        n = len(rr)
        det = sum(1 for r in rr if r["detected"])
        return n, det

    print(f"{'组别':<12}{'段数':<6}{'检出':<6}{'未检出':<8}")
    print("-" * 40)
    n_ce, d_ce = grp_stats(clean_empty)
    n_ee, d_ee = grp_stats(excl_empty)
    print(f"{'空车(16)':<12}{n_ce:<6}{d_ce:<6}{n_ce - d_ce:<8}")
    print(f"{'空车排除(6)':<12}{n_ee:<6}{d_ee:<6}{n_ee - d_ee:<8}")
    for g in ["有人·右后", "有人·主驾", "有人·左后"]:
        rr = [r for r in rows if r["group"] == g]
        n, det = grp_stats(rr)
        print(f"{g:<12}{n:<6}{det:<6}{n - det:<8}")
    tp = sum(1 for r in man if r["detected"])
    tn = n_ce - d_ce
    print("-" * 40)
    print(f"准确率(干净空车16 + 有人{len(man)}) = {(tp + tn)}/{n_ce + len(man)} = "
          f"{(tp + tn) / (n_ce + len(man)) * 100:.1f}%")
    print(f"  干净空车误报 {d_ce}/{n_ce}；排除段检出 {d_ee}/{n_ee}")
    missed = [r["name"] for r in man if not r["detected"]]
    if missed:
        print(f"  漏报：{missed}")
    fp = [r["name"] for r in clean_empty if r["detected"]]
    if fp:
        print(f"  干净空车误报：{fp}")
    print(f"输出目录：{OUT}")


if __name__ == "__main__":
    main()

"""重新生成 5 组录音的活体检测分析与可视化（工作空间重置后重建）。

组别：
  fujiadoor   -> recordings_18k_high/fujiadoor_*（空车自标定）
  youhoudoor  -> recordings_18k_high/youhoudoor_*（min_match_ratio=6.0）
  xiaopeng    -> recordings_xiaopeng/dual_*
  probe18k    -> recordings_probe18k/dual_*（排除 dual_empty06/07/08/18/19/20）
  probe18k_30gain -> recordings_probe18k_30gain/dual_*（关离散度门）
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.replay import load_csi, summarise
from core.calibration import collect_frame_stats, build_profile_from_stats
from core.pipeline import SASPipeline
from core.config import DetectorConfig

ROOT = Path("/workspace")
HW_F_MAX = 18000.0

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EMPTY_COLOR = "#2e7d32"
MAN_COLOR = "#c62828"
EXCL_COLOR = "#9e9e9e"
TH_COLOR = "#1565c0"


# ---------------------------------------------------------------------------
# 底层：标定 + 回放（带 min_match_ratio 控制，绕过 run_wav 的固定默认值）
# ---------------------------------------------------------------------------

def calibrate(empty_files, min_match_ratio=9.0, disable_dispersion=False):
    calib = []
    for p in empty_files:
        amp, times, meta = load_csi(p, hw_f_max=HW_F_MAX, min_match_ratio=min_match_ratio)
        b_rms = meta.pop("_band_rms", None)
        stats = collect_frame_stats(amp, times, float(meta["csi_fs"]), band_rms=b_rms)
        calib.append(stats)
    profile = build_profile_from_stats(calib, hw_f_max=HW_F_MAX, write=False)
    if disable_dispersion:
        profile["g_dispersion_threshold"] = None
    return profile


def run_one(path, background, min_match_ratio=9.0):
    amp, times, meta = load_csi(path, hw_f_max=HW_F_MAX, min_match_ratio=min_match_ratio)
    b_rms = meta.pop("_band_rms", None)
    pipe = SASPipeline(DetectorConfig(), fs=float(meta["csi_fs"]), background=background)
    frames = []
    for idx, (t, a) in enumerate(zip(times, amp)):
        br = float(b_rms[idx]) if b_rms is not None and idx < len(b_rms) else None
        frame = pipe.step(float(t), a, band_rms=br)
        if frame is not None:
            frames.append(frame)
    return frames, summarise(frames, meta)


# ---------------------------------------------------------------------------
# 组别配置
# ---------------------------------------------------------------------------

def make_group(name, directory, empty_pat, occ_pats, min_match_ratio=9.0,
               exclude=(), disable_dispersion=False):
    d = ROOT / directory
    all_empty = sorted(d.glob(empty_pat + "*.wav"))
    excl_set = {e + ".wav" for e in exclude}
    empty = [p for p in all_empty if p.name not in excl_set]
    excluded = [p for p in all_empty if p.name in excl_set]
    occ = []
    for pat in occ_pats:
        occ.extend(sorted(d.glob(pat + "*.wav")))
    occ = list(dict.fromkeys(occ))  # 去重：前缀重叠的 glob 会把同一文件重复加入
    return {
        "name": name,
        "directory": directory,
        "empty": empty,
        "excluded_empty": excluded,
        "occ": occ,
        "min_match_ratio": min_match_ratio,
        "disable_dispersion": disable_dispersion,
    }


GROUPS = [
    make_group(
        "fujiadoor", "recordings_18k_high", "fujiadoor_empty",
        ["fujiadoor_man_zhujia", "fujiadoor_man_zhujia_activate", "fujiadoor_man_zuohou"],
    ),
    make_group(
        "youhoudoor", "recordings_18k_high", "youhoudoor_empty",
        ["youhoudoor_man_zhujia_quite", "youhoudoor_man_zuohou", "youhoudoor_man_zuohou_quite"],
        min_match_ratio=6.0,
    ),
    make_group(
        "xiaopeng", "recordings_xiaopeng", "dual_empty",
        ["dual_youhou", "dual_zhujia", "dual_zuohou"],
    ),
    make_group(
        "probe18k", "recordings_probe18k", "dual_empty",
        ["dual_man_youhou", "dual_man_zhujia", "dual_man_zuohou"],
        exclude=["dual_empty06", "dual_empty07", "dual_empty08",
                 "dual_empty18", "dual_empty19", "dual_empty20"],
    ),
    make_group(
        "probe18k_30gain", "recordings_probe18k_30gain", "dual_empty",
        ["dual_man_zuohou"],
        disable_dispersion=True,
    ),
]


def subgroup_of(group_name, fname):
    """返回 (类别, 是否有人)。乘员位置用独立 token 判定，避免门名干扰。"""
    if "empty" in fname:
        return "空车", False
    if "zhujia" in fname:
        if "activate" in fname:
            return "有人·主驾激活", True
        if "quite" in fname:
            return "有人·主驾静", True
        return "有人·主驾", True
    if "zuohou" in fname:
        if "quite" in fname:
            return "有人·左后静", True
        return "有人·左后", True
    # "youhoudoor" 是门位置不是乘员；右后乘员是 dual_youhou / dual_man_youhou
    if "youhou" in fname and "youhoudoor" not in fname:
        return "有人·右后", True
    return "有人", True


# ---------------------------------------------------------------------------
# 处理单个组
# ---------------------------------------------------------------------------

def process_group(g):
    name = g["name"]
    mrr = g["min_match_ratio"]
    out = ROOT / f"output_{name}"
    out.mkdir(exist_ok=True)

    print(f"\n=== {name} ===")
    print(f"  空车标定段数: {len(g['empty'])}  排除段: {len(g['excluded_empty'])}  "
          f"有人段: {len(g['occ'])}  min_match_ratio={mrr}")
    profile = calibrate(g["empty"], min_match_ratio=mrr,
                        disable_dispersion=g["disable_dispersion"])
    th = profile["g_level_threshold"]
    print(f"  ḡ阈值={th:.4f}  g_rule={profile['gbar_operating_point'].get('g_rule')}  "
          f"disp_rule={profile['gbar_operating_point'].get('dispersion_rule')}  "
          f"disp_threshold={profile.get('g_dispersion_threshold')}")

    # 回放所有文件
    rows = []
    for p in g["empty"] + g["excluded_empty"] + g["occ"]:
        label, is_man = subgroup_of(name, p.stem)
        frames, m = run_one(p, profile, min_match_ratio=mrr)
        gl = np.array([f["features"]["g_level"] if f["features"]["g_level"] is not None
                       else np.nan for f in frames], dtype=float)
        mm = np.array([f["features"]["mod_motion"] for f in frames], dtype=float)
        t = np.array([f["t"] for f in frames], dtype=float)
        bpm = np.array([f["state"]["bpm"] if f["state"]["bpm"] is not None else np.nan
                        for f in frames], dtype=float)
        presence = np.array([1.0 if f["state"]["presence"] else 0.0 for f in frames])
        motion = np.array([1.0 if f["state"]["motion_detected"] else 0.0 for f in frames])
        rows.append({
            "name": p.stem,
            "label": label,
            "is_man": is_man,
            "excluded": p.name in {e.name for e in g["excluded_empty"]},
            "detected": bool(m["detected"]),
            "alarm_at": m["alarm_at"],
            "bpm_median": m["bpm_median"],
            "gl": gl, "mm": mm, "t": t, "bpm": bpm,
            "presence": presence, "motion": motion,
        })

    # 排序：空车在前，有人在后
    rows.sort(key=lambda r: (r["excluded"], r["is_man"], r["name"]))

    clean_empty = [r for r in rows if not r["is_man"] and not r["excluded"]]
    excl = [r for r in rows if r["excluded"]]
    man = [r for r in rows if r["is_man"]]

    # ---------- 1. 检测结果总览 ----------
    fig, ax = plt.subplots(figsize=(11, max(4.5, 0.32 * len(rows) + 1.5)))
    y = np.arange(len(rows))
    colors = [EXCL_COLOR if r["excluded"] else (MAN_COLOR if r["detected"] else EMPTY_COLOR)
              for r in rows]
    ax.barh(y, [1] * len(rows), color=colors, height=0.6, alpha=0.9)
    for yi, r in zip(y, rows):
        if r["excluded"]:
            lab = "检出" if r["detected"] else "未检出"
            txt = f"排除·{lab}"
        else:
            lab = "检出" if r["detected"] else "未检出"
            extra = f"  告警@{r['alarm_at']:.1f}s" if r["alarm_at"] else ""
            bpm = f"  BPM {r['bpm_median']:.1f}" if r["bpm_median"] else ""
            txt = f"{lab}{extra}{bpm}"
        ax.text(0.51, yi, txt, va="center", fontsize=7,
                color="#111" if (r["detected"] or r["excluded"]) else "#fff")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['name']}  [{r['label']}]" for r in rows], fontsize=6)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_xlabel(f"红=检出有人 · 绿=未检出(空车) · 灰=排除空车段    "
                  f"空车{len(clean_empty)} / 排除{len(excl)} / 有人{len(man)}", fontsize=9)
    ax.set_title(f"{name} 检测结果（{len(g['empty'])} 段空车自标定）", fontsize=12, weight="bold")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "01_detection_summary.png", dpi=130)
    plt.close(fig)

    # ---------- 2. 判别特征分布 ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    # 按子类聚合
    sub_order = []
    for r in rows:
        if r["label"] not in sub_order:
            sub_order.append(r["label"])
    grouped = {s: [r for r in rows if r["label"] == s] for s in sub_order}
    pos, gvals, mmvals, gcols = [], [], [], []
    for i, s in enumerate(sub_order):
        for j, r in enumerate(grouped[s]):
            pos.append(i * 2 + j * 0.1)
            gvals.append(r["gl"][np.isfinite(r["gl"])])
            mmvals.append(r["mm"])
            gcols.append(EXCL_COLOR if r["excluded"]
                         else (EMPTY_COLOR if not r["is_man"] else MAN_COLOR))
    ax = axes[0]
    parts = ax.violinplot(gvals, positions=pos, showmedians=True, widths=0.12)
    for pc, c in zip(parts["bodies"], gcols):
        pc.set_facecolor(c); pc.set_alpha(0.5)
    ax.axhline(th, color=TH_COLOR, ls="--", lw=1.3, label=f"ḡ阈值={th:.3f}")
    ax.set_xticks([i * 2 + 0.3 for i in range(len(sub_order))])
    ax.set_xticklabels([f"{s}\n({len(grouped[s])}段)" for s in sub_order], fontsize=7.5)
    ax.set_ylabel("g_level  ḡ")
    ax.set_title(f"{name}：运动判别主特征 ḡ", fontsize=11, weight="bold")
    ax.legend(fontsize=8)
    ax = axes[1]
    parts = ax.violinplot(mmvals, positions=pos, showmedians=True, widths=0.12)
    for pc, c in zip(parts["bodies"], gcols):
        pc.set_facecolor(c); pc.set_alpha(0.5)
    ax.set_xticks([i * 2 + 0.3 for i in range(len(sub_order))])
    ax.set_xticklabels([f"{s}\n({len(grouped[s])}段)" for s in sub_order], fontsize=7.5)
    ax.set_ylabel("mod_motion")
    ax.set_title(f"{name}：运动互补特征 mod_motion", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(out / "02_feature_discrimination.png", dpi=130)
    plt.close(fig)

    # ---------- 3. 时间线对比 ----------
    pick_empty = clean_empty[0] if clean_empty else None
    pick_man = man[0] if man else None
    if pick_empty is not None and pick_man is not None:
        fig, axes = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True)
        for ax, r, title in [
            (axes[0], pick_empty, f"空车：{pick_empty['name']}（应无检出）"),
            (axes[1], pick_man, f"有人：{pick_man['name']}（应检出）"),
        ]:
            ax.plot(r["t"], r["gl"], color=TH_COLOR, lw=1.2, label="g_level ḡ")
            ax.axhline(th, color=TH_COLOR, ls="--", lw=1, alpha=0.7)
            ax.fill_between(r["t"], 0, 1, where=r["presence"].astype(bool),
                            color=MAN_COLOR, alpha=0.18, label="存在锁存")
            ax.fill_between(r["t"], 0, 1, where=r["motion"].astype(bool),
                            color="#f9a825", alpha=0.25, label="运动证据")
            vmax = float(np.nanmax(r["gl"])) if np.isfinite(r["gl"]).any() else 1.0
            ax.set_ylim(0, max(1.1, vmax * 1.05))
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
                ax.axvline(r["alarm_at"], color=MAN_COLOR, lw=1.6)
                ax.text(r["alarm_at"] + 0.3, 0.85, f"告警 {r['alarm_at']:.1f}s",
                        color=MAN_COLOR, fontsize=9, weight="bold")
        axes[-1].set_xlabel("时间 (s)")
        fig.tight_layout()
        fig.savefig(out / "03_timeline_comparison.png", dpi=130)
        plt.close(fig)

    # ---------- 汇总 ----------
    def cnt(rr):
        return sum(1 for r in rr if r["detected"])

    tp = cnt(man)
    tn = len(clean_empty) - cnt(clean_empty)
    fp = cnt(clean_empty)
    fn = len(man) - tp
    print(f"  空车(干净): 误报 {fp}/{len(clean_empty)}  排除段检出 {cnt(excl)}/{len(excl)}")
    from collections import Counter
    by_sub = Counter()
    by_sub_det = Counter()
    for r in man:
        by_sub[r["label"]] += 1
        if r["detected"]:
            by_sub_det[r["label"]] += 1
    for s in sorted(by_sub):
        print(f"    {s}: {by_sub_det[s]}/{by_sub[s]}")
    total = len(clean_empty) + len(man)
    acc = (tp + tn) / total * 100 if total else 0.0
    print(f"  准确率(干净空车+有人) = {tp + tn}/{total} = {acc:.1f}%  "
          f"(TP={tp} TN={tn} FP={fp} FN={fn})")
    missed = [r["name"] for r in man if not r["detected"]]
    if missed:
        print(f"  漏报: {missed}")
    if fp:
        print(f"  误报: {[r['name'] for r in clean_empty if r['detected']]}")
    return out


def main():
    for g in GROUPS:
        try:
            process_group(g)
        except Exception as e:
            print(f"\n!!! {g['name']} 处理失败: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()

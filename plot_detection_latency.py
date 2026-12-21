#!/usr/bin/env python3
"""绘制 youqian_zuohou_dual 各有人样本“判定为有人”所需时间。

读取 stats_detection_latency.py 生成的
data/validation_output/youqian_zuohou_dual_latency.json，输出一张散点图：
  * X 轴按座位位置分组（主驾/副驾/左后/右后/中后）；
  * Y 轴为 presence_at（首次锁存有人的时刻，自 t=0 起算）；
  * 蓝色 = 有人静止，橙色 = 有人活动，红色叉 = 40 s 内未检出（漏检）。

用法：python3 plot_detection_latency.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei"]
matplotlib.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent
JSON = ROOT / "data" / "validation_output" / "youqian_zuohou_dual_latency.json"
OUT = ROOT / "data" / "validation_output" / "youqian_zuohou_dual_latency.png"

POSITIONS = ["主驾", "副驾", "左后", "右后", "中后"]
COLOR_STATIC = "#2b6cb0"   # 有人静止
COLOR_ACTIVE = "#dd6b20"   # 有人活动
COLOR_MISS = "#c53030"     # 漏检
MISS_Y = 42.0              # 漏检样本标在录音时长上方


def main() -> int:
    rows = json.loads(JSON.read_text(encoding="utf-8"))
    man = [r for r in rows if not r["empty"]]

    # 按位置分组
    groups = {p: [] for p in POSITIONS}
    groups["未知"] = []
    for r in man:
        groups[r["position"] or "未知"].append(r)

    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    rng = np.random.default_rng(0)

    for xi, pos in enumerate(POSITIONS):
        items = sorted(groups[pos], key=lambda r: (r["presence_at"] is None,
                                                   r["presence_at"] or 0.0))
        for k, r in enumerate(items):
            jx = xi + rng.uniform(-0.32, 0.32)
            if r["presence_at"] is None:
                ax.scatter(jx, MISS_Y, marker="x", s=70, color=COLOR_MISS,
                           linewidths=1.8, zorder=5)
            else:
                color = COLOR_ACTIVE if "活动" in r["scene"] else COLOR_STATIC
                ax.scatter(jx, r["presence_at"], s=46, color=color, alpha=0.82,
                           edgecolors="white", linewidths=0.4, zorder=3)

    # 漏检区背景
    ax.axhspan(40.0, 44.0, color=COLOR_MISS, alpha=0.06, zorder=0)
    ax.text(4.65, 43.0, "漏检区\n（40 s 内未判定）", ha="right", va="top",
            fontsize=9, color=COLOR_MISS)

    # 平均线
    detected = [r["presence_at"] for r in man if r["presence_at"] is not None]
    mean_t = float(np.mean(detected))
    ax.axhline(mean_t, color="#555", linestyle="--", linewidth=1.0, zorder=2)
    ax.text(4.68, mean_t + 0.6, f"检出样本平均 {mean_t:.1f} s", ha="right",
            va="bottom", fontsize=10, color="#333", fontweight="bold")

    n = len(man)
    n_det = len(detected)
    n_miss = n - n_det
    ax.set_title(
        f"有人样本判定为有人所需时间（youqian_zuohou_dual）\n"
        f"检出 {n_det}/{n} = {n_det / n * 100:.1f}%    "
        f"平均 {mean_t:.1f} s    漏检 {n_miss} 段",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax.set_xticks(range(len(POSITIONS)))
    ax.set_xticklabels(POSITIONS, fontsize=11)
    ax.set_ylabel("判定为有人所需时间  presence_at (s)", fontsize=11)
    ax.set_xlabel("座位位置", fontsize=11)
    ax.set_ylim(0, 45)
    ax.set_yticks(range(0, 45, 5))
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # 图例
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="o", linestyle="", color=COLOR_STATIC,
               label="有人静止（检出）", markersize=8),
        Line2D([], [], marker="o", linestyle="", color=COLOR_ACTIVE,
               label="有人活动（检出）", markersize=8),
        Line2D([], [], marker="x", linestyle="", color=COLOR_MISS,
               label="漏检（未判定）", markersize=9, markeredgewidth=2),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=9, framealpha=0.9)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"图已保存: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

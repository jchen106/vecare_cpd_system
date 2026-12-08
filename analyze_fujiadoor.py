"""fujiadoor 18k_high 活体(存在)检测分析 + 可视化。

用空车标定基线跑一遍检测，产出：
  1. 检测结果总览（空车 vs 有人）
  2. 判别特征分布（g_level ḡ / mod_motion）空车 vs 有人
  3. 代表性文件的检测时间线（g_level / 存在 / 告警 / BPM）
  4. 原始波形与频谱对比
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import calibration as calib
from core.config import plan_band
from core.replay import run_wav

ROOT = Path("/workspace")
DATA = ROOT / "recordings_18k_high"
OUT = ROOT / "output_fujiadoor"
OUT.mkdir(exist_ok=True)

HW_F_MAX = 18000.0
band = plan_band(HW_F_MAX)
background = calib.load_empty_calibration(band.n_carriers, source="wav")
assert background is not None, "需要先生成空车标定基线"

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def group_of(name: str) -> str:
    if "empty" in name:
        return "空车"
    if "activate" in name:
        return "有人·主驾激活"
    if "zuohou" in name:
        return "有人·左后"
    if "zhujia" in name:
        return "有人·主驾"
    return "其它"


def run_one(path: Path) -> dict:
    res = run_wav(path, hw_f_max=HW_F_MAX, background=background, require_qc=False)
    frames = res["frames"]
    m = res["metrics"]
    g = np.array([f["features"]["g_level"] for f in frames
                  if f["features"]["g_level"] is not None], dtype=float)
    gf = np.array([f["features"]["g_level_fast"] for f in frames
                   if f["features"]["g_level_fast"] is not None], dtype=float)
    mm = np.array([f["features"]["mod_motion"] for f in frames], dtype=float)
    disp = np.array([f["features"]["g_dispersion"] for f in frames], dtype=float)
    t = np.array([f["t"] for f in frames], dtype=float)
    gl = np.array([f["features"]["g_level"] if f["features"]["g_level"] is not None else np.nan
                   for f in frames], dtype=float)
    bpm = np.array([f["state"]["bpm"] if f["state"]["bpm"] is not None else np.nan
                    for f in frames], dtype=float)
    presence = np.array([1.0 if f["state"]["presence"] else 0.0 for f in frames])
    alarm = np.array([1.0 if f["state"]["alarm"] else 0.0 for f in frames])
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
        "g_level": g,
        "g_level_fast": gf,
        "mod_motion": mm,
        "g_dispersion": disp,
        "t": t,
        "g_level_ts": gl,
        "bpm": bpm,
        "presence": presence,
        "alarm": alarm,
        "motion": motion,
    }


def main() -> None:
    files = sorted(DATA.glob("fujiadoor*.wav"))
    rows = [run_one(p) for p in files]
    rows.sort(key=lambda r: (r["group"] != "空车", r["name"]))

    empty = [r for r in rows if r["group"] == "空车"]
    man = [r for r in rows if r["group"] != "空车"]

    # ---------- 1. 检测结果总览 ----------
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
    ax.set_yticklabels([f"{r['name']}  [{r['group']}]" for r in rows], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_xlabel(f"红色=检测到有人 · 绿色=未检出（空车）    空车 {len(empty)} 段 / 有人 {len(man)} 段",
                  fontsize=9)
    ax.set_title("fujiadoor 18k_high 活体(存在)检测结果（带空车标定）", fontsize=12, weight="bold")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "01_detection_summary.png", dpi=130)
    plt.close(fig)

    # ---------- 2. 判别特征分布 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    # 2a. g_level (ḡ)
    ax = axes[0]
    empty_g = [r["g_level"] for r in empty]
    man_g = [r["g_level"] for r in man]
    parts = ax.violinplot(empty_g + man_g, positions=list(range(len(empty) + len(man))),
                          showmedians=True, widths=0.8)
    for pc, r in zip(parts["bodies"], empty + man):
        pc.set_facecolor("#2e7d32" if r["group"] == "空车" else "#c62828")
        pc.set_alpha(0.55)
    ax.set_xticks(list(range(len(empty) + len(man))))
    ax.set_xticklabels([r["name"].replace("fujiadoor_", "") for r in empty + man],
                       rotation=90, fontsize=6.5)
    th = background["g_level_threshold"]
    ax.axhline(th, color="#1565c0", ls="--", lw=1.2, label=f"空车标定阈值 ḡ={th:.3f}")
    ax.set_ylabel("g_level  ḡ（逐载波一阶自相关均值）")
    ax.set_title("运动判别主特征 ḡ：空车 vs 有人", fontsize=11, weight="bold")
    ax.legend(fontsize=8)
    # 2b. mod_motion
    ax = axes[1]
    empty_m = [r["mod_motion"] for r in empty]
    man_m = [r["mod_motion"] for r in man]
    pos = list(range(len(empty) + len(man)))
    parts = ax.violinplot(empty_m + man_m, positions=pos, showmedians=True, widths=0.8)
    for pc, r in zip(parts["bodies"], empty + man):
        pc.set_facecolor("#2e7d32" if r["group"] == "空车" else "#c62828")
        pc.set_alpha(0.55)
    ax.set_xticks(pos)
    ax.set_xticklabels([r["name"].replace("fujiadoor_", "") for r in empty + man],
                       rotation=90, fontsize=6.5)
    ax.set_ylabel("mod_motion（全带 1–5 Hz 调制能量）")
    ax.set_title("运动互补特征 mod_motion", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "02_feature_discrimination.png", dpi=130)
    plt.close(fig)

    # ---------- 3. 时间线对比 ----------
    pick_empty = empty[0]
    pick_man = next((r for r in man if r["group"] == "有人·主驾"), man[0])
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
        # BPM 用副轴（呼吸率数值远高于 ḡ 的 0–1 量程）
        ax2 = ax.twinx()
        if np.isfinite(r["bpm"]).any():
            ax2.plot(r["t"], r["bpm"], color="#6a1b9a", lw=1.4, alpha=0.9, label="BPM")
            ax2.set_ylabel("BPM（呼吸率）", color="#6a1b9a")
            ax2.tick_params(axis="y", colors="#6a1b9a")
        else:
            ax2.set_yticks([])
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8, ncol=3)
        if r["alarm_at"]:
            ax.axvline(r["alarm_at"], color="#c62828", lw=1.6)
            ax.text(r["alarm_at"] + 0.3, 0.85, f"告警 {r['alarm_at']:.1f}s",
                    color="#c62828", fontsize=9, weight="bold")
    axes[-1].set_xlabel("时间 (s)")
    fig.tight_layout()
    fig.savefig(OUT / "03_timeline_comparison.png", dpi=130)
    plt.close(fig)

    # ---------- 4. 波形 + 频谱对比 ----------
    import wave
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    for col, (name, title) in enumerate([
        (pick_empty["name"], "空车"),
        (pick_man["name"], "有人"),
    ]):
        p = DATA / f"{name}.wav"
        with wave.open(str(p), "rb") as w:
            fs = w.getframerate()
            n = w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
        tsec = np.arange(x.size) / fs
        # 波形（取前 0.5 s）
        seg = x[: int(0.5 * fs)]
        axes[0, col].plot(np.arange(seg.size) / fs * 1000, seg, lw=0.4, color="#1565c0")
        axes[0, col].set_title(f"{title}：{name} 波形(前500ms)", fontsize=10)
        axes[0, col].set_xlabel("ms")
        # 频谱（探针带 10.3–16.7 kHz）
        win = x[: fs * 2]
        spec = np.abs(np.fft.rfft(win * np.hanning(win.size)))
        freqs = np.fft.rfftfreq(win.size, 1 / fs)
        axes[1, col].semilogy(freqs / 1000, spec, lw=0.7, color="#1565c0")
        axes[1, col].axvspan(10.3, 16.7, color="#f9a825", alpha=0.15, label="探针带")
        axes[1, col].set_xlim(0, 24)
        axes[1, col].set_title(f"{title}：频谱(0–24 kHz)", fontsize=10)
        axes[1, col].set_xlabel("kHz")
        axes[1, col].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "04_waveform_spectrum.png", dpi=130)
    plt.close(fig)

    # ---------- 打印汇总 ----------
    print(f"{'文件':<34}{'组别':<12}{'判定':<8}{'存在@':<8}{'告警@':<8}{'BPM':<8}{'运动帧'}")
    print("-" * 92)
    for r in rows:
        bpm = f"{r['bpm_median']:.1f}" if r["bpm_median"] else "—"
        print(f"{r['name']:<34}{r['group']:<12}{('检出' if r['detected'] else '未检出'):<8}"
              f"{str(r['presence_at']):<8}{str(r['alarm_at']):<8}{bpm:<8}{r['motion_evidence_frames']}")

    tp = sum(1 for r in man if r["detected"])
    tn = sum(1 for r in empty if not r["detected"])
    fp = sum(1 for r in empty if r["detected"])
    fn = sum(1 for r in man if not r["detected"])
    print("-" * 92)
    print(f"空车(阴性) {len(empty)} 段：正确拒绝 {tn}，误报 {fp}")
    print(f"有人(阳性) {len(man)} 段：正确检出 {tp}，漏报 {fn}")
    print(f"准确率 {(tp + tn)}/{len(rows)} = {(tp + tn) / len(rows) * 100:.1f}%")
    print(f"输出目录：{OUT}")


if __name__ == "__main__":
    main()

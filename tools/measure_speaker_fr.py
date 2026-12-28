"""用 probe18k.wav 测多只扬声器在探测带内的频响。

原理
----
probe18k.wav 是一个 20 ms 周期、10.3–16.7 kHz 的 Kasami 扩频探测信号（见
``core/audio.py``）。播放它、在固定位置用测量麦克风录音，得到的每一帧都是
「探测信号 ⊛ 扬声器-座舱-麦克风冲激响应」的循环卷积。探测信号在 960 点 DFT
网格上的谱是已知的，因此正则化谱除法 ``H = R / S`` 直接给出该帧的复频响；
对多帧取功率平均即得幅频响应 ``|H(f)|``——这正是 SAS 检测链路唯一使用的量。

探测信号只激励 10.3–16.7 kHz，所以测不到更高频的响应；要确认 18 / 20 kHz
上限，请换 ``probe20k.wav`` 或另做扫频。

录音要求
--------
* 每只扬声器单独播放、单独录音；麦克风位置、角度、距离与采集增益全程不变。
* 关闭 AGC / 降噪 / EQ / 空间音频；48 kHz 或更高采样率、16/24/32 bit PCM。
* 每只至少录 10 s 稳定段。播放端与采集端不同源时请用回环或同一块声卡，
  否则帧栅格会漂移（脚本会把这一项判 FAIL）。

用法
----
直接给路径或目录即可，标签自动取文件名，不必再写 ``标签=路径``::

    python3 tools/measure_speaker_fr.py takes/a.wav takes/b.wav
    python3 tools/measure_speaker_fr.py takes/*.wav --plot fr.png
    python3 tools/measure_speaker_fr.py takes/            # 目录下所有 wav
    python3 tools/measure_speaker_fr.py A.wav --take 车机B=takes/b.wav

判定口径沿用项目既有实测门限：正常载波帧间相对抖动 0.013–0.029，滚降区
0.20–0.48；``carrier_health`` 的绝对下限为 0.15，``check_platform.py`` 的载波
跨度提示门为 -10 dB，匹配滤波检测门为 9。
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import wave
from collections import Counter
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.audio import (  # noqa: E402
    Probe,
    carrier_bins,
    carrier_health,
    frame_offsets,
)
from core.config import plan_band  # noqa: E402

TIERS = (14000, 16000, 18000, 20000, 24000)
MATCH_RATIO_MIN = 9.0        # core.audio.match_quality 的实测门限
SPREAD_GATE_DB = -10.0       # tools/check_platform.py 的载波跨度提示门
CLIP_FRACTION_MAX = 1e-3     # 削波样点占比
EDGE_DB = -3.0               # 主判据：-3 dB 上沿
BAND_GUARD_HZ = 1500.0       # plan_band() 的载波带顶 = 硬件上限 - 1.5 kHz


# ---------------------------------------------------------------------------
# 录音读取
# ---------------------------------------------------------------------------
def _decode_wav(path: Path, channel: int | None) -> tuple[np.ndarray, int, int]:
    """读 PCM WAV，可按声道取一路；返回 (samples, fs, n_channels)。

    标准库 ``core.audio.read_wav`` 总是把多声道平均成单声道，做回环参考时会
    把参考通道与测量通道混在一起，因此这里单独解码。
    """
    try:
        with wave.open(str(path), "rb") as w:
            fs = w.getframerate()
            nch = w.getnchannels()
            sw = w.getsampwidth()
            raw = w.readframes(w.getnframes())
    except wave.Error as exc:
        raise RuntimeError(
            f"{path.name}: 无法解析的 WAV（{exc}）；请先转成 16/24/32 bit PCM，"
            f"例如 ffmpeg -i \"{path.name}\" -ar 48000 -c:a pcm_s24le out.wav"
        ) from exc

    if sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
        data = ints.astype(np.float64) / float(1 << 23)
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / float(1 << 31)
    else:
        raise RuntimeError(f"{path.name}: 不支持的采样位宽 {sw} 字节")

    if nch > 1:
        data = data.reshape(-1, nch)
        if channel is None:
            data = data.mean(axis=1)
        else:
            if not 0 <= channel < nch:
                raise RuntimeError(f"{path.name}: 只有 {nch} 个声道，--channel {channel} 越界")
            data = data[:, channel]
    return np.ascontiguousarray(data), int(fs), int(nch)


def _load_recording(path: Path, fs: int, channel: int | None) -> tuple[np.ndarray, int, int]:
    """读取录音并重采样到探测信号的采样率。"""
    x, rec_fs, nch = _decode_wav(path, channel)
    if rec_fs < 40000:
        raise RuntimeError(
            f"{path.name}: 采样率 {rec_fs} Hz 不足以覆盖 16.7 kHz 探测带，"
            "请以 48 kHz 或更高采样率录制"
        )
    if rec_fs != fs:
        g = gcd(int(fs), int(rec_fs))
        x = resample_poly(x, fs // g, rec_fs // g)
    return np.asarray(x, dtype=np.float64), rec_fs, nch


# ---------------------------------------------------------------------------
# 输入路径展开
# ---------------------------------------------------------------------------
def _clean_arg(raw: str) -> str:
    """规整从终端/IDE 粘贴进来的路径。

    常见的两种粘贴残留：把 Python 的 ``r"E:\\...`` 整段复制进命令行（``r`` 不是
    路径的一部分），以及路径外层还带着引号。
    """
    text = raw.strip()
    if len(text) > 1 and text[0] in "rR" and text[1] in "\"'":
        text = text[1:].strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1]
    return text.strip()


def _missing_hint(path: Path) -> str:
    """路径不存在时给出最常见的原因，而不是只说“找不到”。"""
    s = str(path)
    if sys.platform != "win32" and re.match(r"^[A-Za-z]:[\\/]", s):
        return "（这是 Windows 盘符路径，当前 Linux 工作区读不到；请先把文件复制进 /workspace）"
    if sys.platform != "win32" and "\\" in s:
        return "（路径里有反斜杠，Linux 下应写成 /）"
    return ""


def _expand_paths(items: list[str]) -> list[Path]:
    """把命令行里的文件、目录、通配符统一展开成文件列表。

    引号包住的通配符也处理，因为有些终端（或 IDE 的运行面板）不会替我们展开。
    """
    out: list[Path] = []
    for raw in items:
        text = _clean_arg(raw)
        if not text:
            continue
        if glob.has_magic(text):
            out.extend(Path(m) for m in sorted(glob.glob(text, recursive=True)))
            continue
        p = Path(text)
        if p.is_dir():
            out.extend(sorted(p.glob("*.wav")))
            out.extend(sorted(p.glob("*.WAV")))
            continue
        out.append(p)
    # 同一个文件被重复给出时只保留一次，避免对比表里出现两行一样的曲线。
    seen: set[str] = set()
    unique: list[Path] = []
    for p in out:
        key = str(p.resolve()) if p.exists() else str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _display_stem(text: str) -> str:
    """取文件名做标签，同时兼容 Windows 反斜杠路径（Linux 上 Path 不识别它）。"""
    base = text.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    stem = Path(base).stem
    return stem or base


def _auto_labels(paths: list[Path]) -> list[str]:
    """用文件名做标签；重名时补 #2、#3。"""
    stems = [_display_stem(str(p)) for p in paths]
    total = Counter(stems)
    used: Counter[str] = Counter()
    labels: list[str] = []
    for stem in stems:
        used[stem] += 1
        labels.append(stem if total[stem] == 1 else f"{stem}#{used[stem]}")
    return labels


# ---------------------------------------------------------------------------
# 频响分析
# ---------------------------------------------------------------------------
def _smooth_power(freqs: np.ndarray, power: np.ndarray, frac_oct: float) -> np.ndarray:
    """按分数倍频程对功率谱做滑动平均（对数频率上的矩形窗）。"""
    if frac_oct <= 0:
        return np.asarray(power, dtype=np.float64)
    lo = freqs / 2.0 ** (frac_oct / 2.0)
    hi = freqs * 2.0 ** (frac_oct / 2.0)
    cum = np.concatenate([[0.0], np.cumsum(power)])
    i0 = np.searchsorted(freqs, lo, side="left")
    i1 = np.searchsorted(freqs, hi, side="left")
    i1 = np.maximum(i1, i0 + 1)
    return (cum[i1] - cum[i0]) / (i1 - i0)


def _upper_edge(freqs: np.ndarray, level_db: np.ndarray, thr_db: float) -> tuple[float | None, bool]:
    """幅频响应最后一次跌到 ``thr_db`` 的频率；``capped`` 表示到测量上限仍达标。"""
    above = level_db >= thr_db
    if not np.any(above):
        return None, False
    i = int(np.max(np.nonzero(above)[0]))
    return float(freqs[i]), bool(i >= freqs.size - 1)


def _level_at(freqs: np.ndarray, level_db: np.ndarray, f: float) -> float:
    return float(np.interp(float(f), freqs, level_db))


def measure_take(
    label: str,
    path: Path,
    probe_samples: np.ndarray,
    fs: int,
    hw_f_max: float,
    args: argparse.Namespace,
) -> dict:
    """对一段录音做同步、解调与频响统计。"""
    band = plan_band(hw_f_max)
    probe = Probe(samples=probe_samples, fs=fs, kind="kasami", band=band)
    x, rec_fs, nch = _load_recording(path, fs, args.channel)
    if x.size < 3 * probe.length:
        raise RuntimeError(f"{path.name}: 录音过短（{x.size/fs:.2f} s），至少需要 3 个探测周期")

    clip = float(np.mean(np.abs(x) >= 0.999))
    starts, sync = frame_offsets(x, probe)

    n0 = int(round(args.skip_s * fs))
    n1 = n0 + int(round(args.duration_s * fs))
    used = starts[(starts >= n0) & (starts + probe.length <= min(n1, x.size))]
    expected = int(round(args.duration_s * band_fs_csi(fs, probe.length)))
    if used.size < 50:
        raise RuntimeError(
            f"{path.name}: 稳定段内只找到 {used.size} 个可用帧，"
            "确认录到的是 probe 探测音、且播放/采集没有中断"
        )

    L = probe.length
    idx = used[:, None] + np.arange(L, dtype=int)[None, :]
    blocks = x[idx]

    spec = np.fft.rfft(probe_samples)
    power = np.abs(spec) ** 2
    inverse = np.conj(spec) / (power + 1e-6 * float(power.max()))
    cfr = np.fft.rfft(blocks, axis=1) * inverse[None, :]
    freqs = np.fft.rfftfreq(L, 1.0 / fs)

    # 探测信号带外功率比带内低 30 dB 以上，谱除法在那里等于噪声/噪声，必须剔除；
    # 同时只保留探测带设计范围内的频点，避免把滚降边缘的噪声当成响应。
    keep = (power >= 1e-4 * float(power.max())) & (freqs >= band.sweep_lo) & (freqs <= band.sweep_hi)
    freqs, cfr = freqs[keep], cfr[:, keep]
    amp = np.abs(cfr)

    p_mean = np.mean(amp ** 2, axis=0)
    a_mean = amp.mean(axis=0)
    rel_jitter = amp.std(axis=0) / np.maximum(a_mean, 1e-12)
    smooth = _smooth_power(freqs, p_mean, args.smooth_oct)

    ref_hi = min(args.ref_hi, float(freqs.max()))
    ref_mask = (freqs >= args.ref_lo) & (freqs <= ref_hi)
    if not np.any(ref_mask):
        raise RuntimeError(f"{path.name}: 参考带 {args.ref_lo}-{ref_hi:.0f} Hz 不在测量频段内")
    ref = float(np.median(smooth[ref_mask]))
    level_db = 10.0 * np.log10(np.maximum(smooth, ref * 1e-12) / ref)
    raw_db = 10.0 * np.log10(np.maximum(p_mean, ref * 1e-12) / ref)

    edge3, cap3 = _upper_edge(freqs, level_db, EDGE_DB)
    edge6, cap6 = _upper_edge(freqs, level_db, -6.0)
    band_mask = (freqs >= band.f_lo) & (freqs <= band.f_hi)
    in_band = level_db[band_mask]
    ripple = float(np.percentile(in_band, 90) - np.percentile(in_band, 10)) if in_band.size else 0.0

    # 探测信号自身的载波点（本文件按 hw_f_max 规划出的那 24 路）
    probe_carriers = carrier_bins(probe)
    car_bins = [int(np.argmin(np.abs(freqs - f))) for f in probe_carriers]
    car_levels = [float(raw_db[j]) for j in car_bins]
    car_jitter = [float(rel_jitter[j]) for j in car_bins]
    alive, _, health_thr = carrier_health(amp[:, car_bins])

    spread = float(max(car_levels) - min(car_levels)) if car_levels else 0.0
    weakest = float(probe_carriers[int(np.argmin(car_levels))]) if car_levels else None      # type: ignore[arg-type]
    # 两种坏载波要分开看：电平低于 -10 dB 是「带宽不够」，帧间抖动超门限是「根本没信号」。
    dead = [round(float(f)) for f, ok in zip(probe_carriers, alive) if not ok]
    weak = [round(float(f)) for f, db in zip(probe_carriers, car_levels) if db < SPREAD_GATE_DB]

    # 依据 -3 dB 上沿推荐硬件档位：档位 - 1.5 kHz 必须落在上沿之下
    tier = None
    if edge3 is not None:
        usable = [t for t in TIERS if t - BAND_GUARD_HZ <= edge3 + 1e-9]
        tier = max(usable) if usable else None
    tier_carriers: list[float] = []
    tier_low = 0
    if tier is not None:
        tband = plan_band(tier)
        tier_carriers = [float(f) for f in carrier_bins(probe, tband.f_lo, tband.f_hi, tband.n_carriers)]
        tier_low = sum(1 for f in tier_carriers if _level_at(freqs, level_db, f) < SPREAD_GATE_DB)

    gates = {
        "同步匹配比": float(sync.get("match_ratio", 0.0)) >= MATCH_RATIO_MIN,
        "可用帧数": used.size >= 100,
        "无削波": clip <= CLIP_FRACTION_MAX,
        "健康载波过半": int(np.count_nonzero(alive)) >= max(4, len(probe_carriers) // 2),
    }
    timing = float(sync.get("strict_ratio", 0.0))
    loudness = float(10.0 * np.log10(max(float(np.mean(x ** 2)), 1e-20)))

    return {
        "label": label,
        "file": str(path),
        "passed": all(gates.values()),
        "gates": gates,
        "rec_fs": rec_fs,
        "channels": nch,
        "frames": int(used.size),
        "frames_expected": expected,
        "match_ratio": float(sync.get("match_ratio", 0.0)),
        "strict_ratio": timing,
        "period_std_samples": float(sync.get("period_std_samples", 0.0)),
        "clipping": clip,
        "level_dbfs_rms": loudness,
        "measured_band": [float(freqs.min()), float(freqs.max())],
        "ref_band": [float(args.ref_lo), float(ref_hi)],
        "ripple_p10_p90_db": ripple,
        "edge_minus3_hz": edge3,
        "edge_minus3_capped": cap3,
        "edge_minus6_hz": edge6,
        "edge_minus6_capped": cap6,
        "level_at_band_top_db": _level_at(freqs, level_db, band.f_hi),
        "carriers": [float(f) for f in probe_carriers],
        "carrier_levels_db": car_levels,
        "carrier_jitter": car_jitter,
        "carrier_spread_db": spread,
        "weakest_carrier_hz": weakest,
        "dead_carriers_hz": dead,
        "weak_carriers_hz": weak,
        "health_threshold": float(health_thr),
        "suggested_tier_hz": tier,
        "tier_carriers_hz": tier_carriers,
        "tier_carriers_below_gate": int(tier_low),
        "_curve": {"freq": freqs.tolist(), "db": level_db.tolist()},
    }


def band_fs_csi(fs: int, length: int) -> float:
    return fs / length


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def _fmt_hz(f: float | None, capped: bool = False) -> str:
    if f is None:
        return "  n/a "
    text = f"{f/1000:.2f}k"
    return ("≥" + text) if capped else text


def _print_take(r: dict, verbose: bool) -> None:
    status = "PASS" if r["passed"] else "FAIL"
    print(f"\n== {r['label']} [{status}] {r['file']}")
    print(
        f"  采样率 {r['rec_fs']} Hz（{r['channels']} 声道）· "
        f"帧 {r['frames']}/{r['frames_expected']} · 匹配比 {r['match_ratio']:.1f} · "
        f"严格栅格 {r['strict_ratio']*100:.1f}% · 削波 {r['clipping']*100:.3f}% · "
        f"电平 {r['level_dbfs_rms']:.1f} dBFS"
    )
    lo, hi = r["measured_band"]
    print(
        f"  测量频段 {lo/1000:.2f}–{hi/1000:.2f} kHz · 参考带 "
        f"{r['ref_band'][0]/1000:.1f}–{r['ref_band'][1]/1000:.1f} kHz · "
        f"带内纹波(p10–p90) {r['ripple_p10_p90_db']:.1f} dB"
    )
    print(
        f"  -3 dB 上沿 {_fmt_hz(r['edge_minus3_hz'], r['edge_minus3_capped'])} · "
        f"-6 dB 上沿 {_fmt_hz(r['edge_minus6_hz'], r['edge_minus6_capped'])} · "
        f"频带顶电平 {r['level_at_band_top_db']:+.1f} dB"
    )
    tier = r["suggested_tier_hz"]
    print(
        f"  载波跨度 {r['carrier_spread_db']:.1f} dB · 最弱载波 "
        f"{r['weakest_carrier_hz']/1000:.2f} kHz · 死载波（帧间抖动超门限）{r['dead_carriers_hz'] or '无'} · "
        f"低于 {SPREAD_GATE_DB:.0f} dB 的载波 {r['weak_carriers_hz'] or '无'}"
    )
    if tier is None:
        print("  建议档位：无（-3 dB 上沿低于 14 kHz，容纳不下 4 路载波）")
    else:
        print(
            f"  建议档位 {tier} Hz（载波带顶 {(tier-BAND_GUARD_HZ)/1000:.1f} kHz，"
            f"{len(r['tier_carriers_hz'])} 路；其中 {r['tier_carriers_below_gate']} 路低于 "
            f"{SPREAD_GATE_DB:.0f} dB）"
        )
    failed = [name for name, ok in r["gates"].items() if not ok]
    if failed:
        print(f"  未通过：{'、'.join(failed)}")
        print("  该段未通过质检，上面的频响数值不可用于选型，先修同步/电平/录音。")
    if verbose:
        print("    载波频率  相对电平  帧间抖动  状态")
        for f, db, jit in zip(r["carriers"], r["carrier_levels_db"], r["carrier_jitter"]):
            state = "OK" if jit < r["health_threshold"] else "DEAD"
            print(f"    {f/1000:7.2f}k  {db:+7.1f}  {jit:8.3f}  {state}")


def _print_summary(results: list[dict]) -> None:
    print("\n== 对比 ==")
    print("  扬声器                    -3dB上沿   -6dB上沿   纹波    跨度   建议档位  QC")
    for r in results:
        if "error" in r:
            print(f"  {r['label'][:22]:22s}  ERROR: {r['error']}")
            continue
        tier = "-" if (r["suggested_tier_hz"] is None or not r["passed"]) else str(r["suggested_tier_hz"])
        print(
            f"  {r['label'][:22]:22s}  "
            f"{_fmt_hz(r['edge_minus3_hz'], r['edge_minus3_capped']):>9s}  "
            f"{_fmt_hz(r['edge_minus6_hz'], r['edge_minus6_capped']):>9s}  "
            f"{r['ripple_p10_p90_db']:5.1f}dB  "
            f"{r['carrier_spread_db']:5.1f}dB  {tier:>7s}  "
            f"{'PASS' if r['passed'] else 'FAIL'}"
        )
    tiers = [r["suggested_tier_hz"] for r in results
             if r.get("suggested_tier_hz") and r.get("passed")]
    if tiers:
        print(
            f"\n  整体建议档位：{min(tiers)} Hz（取所有扬声器中最保守的一只；"
            "系统频带不能超过任何一只的 -3 dB 上沿 - 1.5 kHz）"
        )
    print("  提示：probe18k 只激励 10.3–16.7 kHz，上沿若标 ≥16.7k 表示已到测量上限。")


def _plot(results: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    for r in results:
        if "error" in r:
            continue
        f = np.asarray(r["_curve"]["freq"])
        db = np.asarray(r["_curve"]["db"])
        ax.plot(f / 1000.0, db, lw=1.4, label=r["label"])
        if r["edge_minus3_hz"]:
            ax.axvline(r["edge_minus3_hz"] / 1000.0, color=ax.lines[-1].get_color(),
                       ls=":", lw=1.0, alpha=0.7)
    ax.axhline(EDGE_DB, color="0.35", ls="--", lw=1.0)
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Relative level (dB, ref 10.5–12.5 kHz)")
    ax.set_title("Speaker frequency response · probe18k.wav")
    ax.set_ylim(-30, 6)
    ax.grid(True, alpha=0.25)
    ticks = list(range(10000, 18001, 1000))
    ax.set_xticks([t / 1000.0 for t in ticks])
    ax.set_xlim(10.0, 17.0)
    ax.text(10.05, EDGE_DB + 0.7, "-3 dB", fontsize=8, color="0.35")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def _parse_take(text: str) -> tuple[str, str]:
    norm = _clean_arg(text)
    if "=" in norm:
        label, raw = norm.split("=", 1)
        return label.strip(), _clean_arg(raw)
    return _display_stem(norm), norm


def _build_jobs(args: argparse.Namespace) -> list[tuple[str, Path]]:
    """位置参数自动取标签，``--take`` 只用于需要自定义标签的场合。"""
    jobs: list[tuple[str, Path]] = []
    files = _expand_paths(args.paths)
    jobs.extend(zip(_auto_labels(files), files))
    for spec in args.take or []:
        label, raw = _parse_take(spec)
        matches = _expand_paths([raw])
        for i, path in enumerate(matches):
            jobs.append((label if len(matches) == 1 else f"{label}#{i + 1}", path))
        if not matches:
            jobs.append((label, Path(raw)))
    return jobs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="用 probe WAV 测多只扬声器在探测带内的频响",
        epilog="示例：python3 tools/measure_speaker_fr.py takes/*.wav --plot fr.png",
    )
    ap.add_argument("paths", nargs="*", metavar="录音",
                    help="录音 WAV 文件或目录，可多个，支持通配符；标签取文件名")
    ap.add_argument("--probe", default="probe18k.wav", help="探测音 WAV（默认 probe18k.wav）")
    ap.add_argument("--take", action="append", metavar="[标签=]录音",
                    help="可选：需要自定义标签时使用，可重复")
    ap.add_argument("--channel", type=int, default=None,
                    help="录音声道索引（0 起）。默认多声道取平均；有回环参考时指定测量声道")
    ap.add_argument("--hw-f-max", type=float, default=None, metavar="HZ",
                    help="探测音对应的硬件上限；默认从文件名 probe<N>k.wav 解析")
    ap.add_argument("--skip-s", type=float, default=1.0, help="跳过开头秒数（默认 1.0）")
    ap.add_argument("--duration-s", type=float, default=10.0, help="分析时长（默认 10 s）")
    ap.add_argument("--smooth-oct", type=float, default=1.0 / 12.0,
                    help="分数倍频程平滑（默认 1/12；0 关闭）")
    ap.add_argument("--ref-lo", type=float, default=10500.0, help="参考带下限（默认 10.5 kHz）")
    ap.add_argument("--ref-hi", type=float, default=12500.0, help="参考带上限（默认 12.5 kHz）")
    ap.add_argument("--plot", default=None, metavar="PNG", help="输出对比曲线图")
    ap.add_argument("--json", default=None, metavar="JSON", help="输出机器可读结果")
    ap.add_argument("--verbose", action="store_true", help="打印逐载波明细")
    args = ap.parse_args(argv)

    jobs = _build_jobs(args)
    if not jobs:
        ap.error("没有输入录音：直接给 WAV 路径/目录，或用 --take 指定")

    probe_path = Path(args.probe)
    if not probe_path.exists():
        print(f"找不到探测音：{probe_path}", file=sys.stderr)
        return 2
    hw = args.hw_f_max
    if hw is None:
        m = re.search(r"probe(\d+)k", probe_path.stem, re.I)
        hw = float(m.group(1)) * 1000.0 if m else 20000.0
    try:
        plan_band(hw)
    except ValueError as exc:
        print(f"--hw-f-max={hw:.0f} 无法规划频带：{exc}", file=sys.stderr)
        return 2

    probe_raw, fs, _ = _decode_wav(probe_path, None)
    length = int(round(fs * 0.02))
    if probe_raw.size < length:
        print(f"{probe_path}: 文件不足一个 20 ms 探测周期", file=sys.stderr)
        return 2
    probe_samples = probe_raw[:length].copy()
    print(f"探测音 {probe_path} · {fs} Hz · 周期 {length} 采样 · "
          f"频带 {plan_band(hw).sweep_lo/1000:.1f}–{plan_band(hw).sweep_hi/1000:.1f} kHz · "
          f"共 {len(jobs)} 段录音")

    results: list[dict] = []
    for label, path in jobs:
        if not path.exists():
            results.append({"label": label, "error": f"找不到文件 {path}{_missing_hint(path)}"})
            continue
        try:
            results.append(measure_take(label, path, probe_samples, fs, hw, args))
        except RuntimeError as exc:
            results.append({"label": label, "error": str(exc)})

    for r in results:
        if "error" in r:
            print(f"\n== {r['label']} [ERROR] {r['error']}")
        else:
            _print_take(r, args.verbose)
    _print_summary(results)

    if args.plot:
        good = [r for r in results if "error" not in r and r["passed"]]
        if good:
            _plot(good, Path(args.plot))
            print(f"\n曲线已写入 {args.plot}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps(_sanitize({"probe": str(probe_path), "hw_f_max": hw, "takes": results}),
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"结果已写入 {args.json}")

    bad = [r for r in results if "error" in r or not r.get("passed")]
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())

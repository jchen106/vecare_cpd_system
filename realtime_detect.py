# -*- coding: utf-8 -*-
"""实时 CPD 检测 + 上位机界面，基于历史空舱标定数据。

============================================================
这是一个**独立新增**的实时检测程序，复用 core.* 与 live_audio.LiveAudioEngine，
不改动任何现有检测逻辑。它把三件事串起来：

  1. 标定 —— 用历史空舱 WAV/FLAC 录音（如 demo_empty + demo_empty_noise）生成
     data/calibration/empty_cabin.json（ffmpeg 解码，复用 build_profile_from_stats）；
  2. 实时检测 —— 复用 live_audio.LiveAudioEngine：全双工声卡边放 Kasami 探测音、
     边采集回波，逐块解调 CSI 后送入 SASPipeline，得到「有人/空舱」判定；
  3. 上位机界面 —— 内置一个精简 HTTP 服务（仅标准库），浏览器打开即可看到
     有人/空舱大字状态 + 呼吸/运动/告警/倒计时等关键指标，1 秒刷新一次。

用法：
    # 只做标定（生成 empty_cabin.json）
    python realtime_detect.py --calibrate-only

    # 标定（若缺失）+ 启动实时检测与界面
    python realtime_detect.py --port 8091 --hw-f-max 18000

依赖：实时采集需要 `pip install sounddevice`；标定与界面无需 sounddevice。
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.acceptance import probe_from_wav
from core.audio import band_rms_per_frame, carrier_bins, estimate_csi, frame_offsets
from core.calibration import build_profile_from_stats, collect_frame_stats, load_empty_calibration
from core.config import DetectorConfig

# 默认历史空舱标定数据目录（demo_empty + demo_empty_noise）
DEFAULT_EMPTY_DIRS = [
    Path("/home/jchen/project/1214/youqian_zuohou_dual/empty"),
    Path("/home/jchen/project/1214/youqian_zuohou_dual/empty_noise"),
]


# ---------------------------------------------------------------------------g g i
# 音频读取（ffmpeg 解码 flac/wav，单声道）
# ---------------------------------------------------------------------------

def _ffprobe_channels(path: Path) -> int:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "a:0",
           "-show_entries", "stream=channels,sample_rate", "-of", "json", str(path)]
    return int(json.loads(subprocess.run(cmd, capture_output=True, check=True).stdout)
               ["streams"][0]["channels"])


def load_mono(path: Path, target_fs: int) -> np.ndarray:
    """ffmpeg 解码为 float64 单声道（多声道取第 0 声道）。"""
    nch = _ffprobe_channels(path)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path),
           "-ar", str(target_fs),
           "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    data = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    if nch > 1:
        data = data.reshape(-1, nch)[:, 0]
    return data


# ---------------------------------------------------------------------------
# 历史录音（WAV/FLAC）空车标定
# ---------------------------------------------------------------------------

def calibrate_from_recordings(
    audio_paths: list[Path],
    probe,
    hw_f_max: float,
    cfg: DetectorConfig,
    write: bool = True,
) -> dict:
    """用历史空舱 WAV/FLAC 录音生成基线（写入 data/calibration/empty_cabin.json）。

    使用 ffmpeg 统一解码；标定产物 source="wav"，n_carriers 随频带，
    因此 live_audio.LiveAudioEngine 的 load_empty_calibration(source="wav") 能直接加载。
    """
    carriers = carrier_bins(probe)
    calib: list[dict] = []
    metas: list[dict] = []
    for p in audio_paths:
        x = load_mono(p, int(probe.fs))
        starts, sync = frame_offsets(x, probe, min_ratio=0.2)
        if starts.size < 2:
            raise RuntimeError(f"{p.name}: 未找到探测音周期")
        cfr, used = estimate_csi(x, probe, carriers, starts=starts)
        amp = np.abs(cfr)
        times = used / float(probe.fs)
        b_rms = band_rms_per_frame(x, probe, used)
        stats = collect_frame_stats(amp, times, float(probe.csi_fs), cfg, band_rms=b_rms)
        calib.append(stats)
        metas.append({"duration_s": round(float(times[-1]) if times.size else 0.0, 2)})

    duration = float(sum(m.get("duration_s", 0.0) for m in metas))
    profile = build_profile_from_stats(
        calib, cfg=cfg, hw_f_max=hw_f_max, duration_s=duration,
        extra={
            "source": "wav",
            "source_files": [p.name for p in audio_paths],
            "csi_fs": float(probe.csi_fs),
        },
        write=write,
    )
    return profile


def scan_audio_files(dirs: list[Path]) -> list[Path]:
    """递归扫描空舱目录中的 WAV/FLAC（扩展名不区分大小写）并去重。"""
    files: dict[Path, Path] = {}
    for d in dirs:
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".wav", ".flac"}:
                files[p.resolve()] = p
    return sorted(files.values(), key=lambda p: str(p))


def describe_audio_dirs(dirs: list[Path]) -> None:
    """在标定前明确区分目录不存在、不是目录和目录内无音频。"""
    for d in dirs:
        if not d.exists():
            print(f"  [不存在] {d}")
        elif not d.is_dir():
            print(f"  [不是目录] {d}")
        else:
            n = sum(
                1 for p in d.rglob("*")
                if p.is_file() and p.suffix.lower() in {".wav", ".flac"}
            )
            print(f"  [目录] {d}：递归发现 {n} 个 WAV/FLAC 文件")


# 兼容旧版本脚本中的函数名。
scan_flacs = scan_audio_files
calibrate_from_flac = calibrate_from_recordings


# ---------------------------------------------------------------------------
# 精简上位机界面（仅标准库）
# ---------------------------------------------------------------------------

_PAGE = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VeCare CPD 实时检测</title>
<style>
 body{font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif;background:#0f1420;
      color:#e6edf3;display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0}
 .card{background:#161d2b;border:1px solid #263041;border-radius:16px;padding:40px 48px;
       text-align:center;min-width:360px;box-shadow:0 8px 40px rgba(0,0,0,.4)}
 .verdict{font-size:72px;font-weight:700;letter-spacing:8px;margin:8px 0 24px}
 .empty{color:#38d996}.occupied{color:#ff5c5c}.alarm{color:#ff2d2d;animation:blink 1s infinite}
 @keyframes blink{50%{opacity:.25}}
 .row{display:flex;justify-content:space-between;padding:10px 4px;border-bottom:1px solid #22304a;
      font-size:15px}.row b{color:#9fb3d0;font-weight:500}
 .val{font-variant-numeric:tabular-nums}
 .hint{color:#5b6b85;font-size:12px;margin-top:18px}
 .badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:12px;margin-left:8px}
 .cal{background:#1f3a2b;color:#38d996}.cold{background:#2a2f3a;color:#9fb3d0}
 .ackbtn{display:none;margin:0 auto 20px;padding:12px 28px;font-size:16px;font-weight:600;
         color:#fff;background:#ff2d2d;border:none;border-radius:10px;cursor:pointer}
 .ackbtn:hover{background:#ff4d4d}
 .ackbtn.acked{background:#2a3a4a;color:#9fb3d0;cursor:default}
</style></head><body>
<div class="card">
 <div style="font-size:14px;color:#9fb3d0">VeCare CPD · 实时声卡监测</div>
 <div class="verdict" id="v">—</div>
 <button class="ackbtn" id="ack">确认告警（静音）</button>
 <div class="row"><b>检测状态</b><span class="val" id="state">—</span></div>
 <div class="row"><b>呼吸率 BPM</b><span class="val" id="bpm">—</span></div>
 <div class="row"><b>运动判据</b><span class="val" id="motion">—</span></div>
 <div class="row"><b>倒计时 / 下车宽限</b><span class="val" id="cd">—</span></div>
 <div class="row"><b>已运行</b><span class="val" id="t">—</span></div>
 <div class="row"><b>标定</b><span class="val" id="cal">—</span></div>
 <div class="hint" id="hint">等待数据…</div>
</div>
<script>
async function poll(){
 try{
  const r=await fetch('/api/status');const s=await r.json();
  const d=s.detector||{},pres=!!d.presence,alarm=!!d.alarm;
  const v=document.getElementById('v');
  const acked=!!d.acknowledged;
  if(alarm&&!acked){v.textContent='告警';v.className='verdict alarm';}
  else if(alarm&&acked){v.textContent='已静音';v.className='verdict occupied';}
  else if(pres){v.textContent='有人';v.className='verdict occupied';}
  else{v.textContent='空舱';v.className='verdict empty';}
  const ack=document.getElementById('ack');
  if(alarm){ack.style.display='inline-block';
   ack.textContent=acked?'已静音（宽限后无人则25s回空舱）':'确认告警（静音）';
   ack.className=acked?'ackbtn acked':'ackbtn';ack.disabled=acked;}
  else{ack.style.display='none';}
  document.getElementById('state').textContent=(d.state||'—')+(alarm?(' · '+d.alarm_reason):'');
  document.getElementById('bpm').textContent=(d.bpm==null?'—':d.bpm+' 次/分');
  document.getElementById('motion').textContent=(d.motion_detected?'检测到运动':'静止');
  const grace=d.ack_grace_remaining;
  document.getElementById('cd').textContent=(grace!=null&&grace>0)?('下车宽限 '+Math.ceil(grace)+' s'):(d.countdown==null?'—':d.countdown+' s');
  document.getElementById('t').textContent=(s.t==null?'—':s.t+' s');
  const c=s.calibration||{};
  document.getElementById('cal').textContent=(c.available?'已标定':'冷启动自适应');
  document.getElementById('hint').textContent=s.audio_health&&s.audio_health.last_error
    ?('错误：'+s.audio_health.last_error):(s.running?'运行中…':'未启动');
 }catch(e){document.getElementById('hint').textContent='接口未就绪';}
}
document.getElementById('ack').onclick=async()=>{try{await fetch('/api/ack',{method:'POST'});poll();}catch(e){}};
setInterval(poll,1000);poll();
</script></body></html>"""


def _json_safe(obj):
    """递归把 inf/-inf/nan 转成 None，保证输出严格合法 JSON。

    Python 的 json.dumps 默认会把 float('-inf') 序列化成 ``-Infinity``，
    这不是合法 JSON，浏览器 response.json() 会直接抛
    "No number after minus sign in JSON"，进而导致上位机卡在「接口未就绪」。
    """
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and not math.isfinite(float(obj)):
        return None
    return obj


class UIHandler(BaseHTTPRequestHandler):
    engine = None

    def log_message(self, *a):  # 安静
        pass

    def _json(self, obj, code=200):
        # allow_nan=False 双保险：经 _json_safe 清洗后不应再出现非有限浮点
        data = json.dumps(_json_safe(obj), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/status":
            eng = self.engine
            st = eng.status() if eng is not None else {"running": False}
            self._json(st)
            return
        body = _PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path == "/api/ack":
            eng = self.engine
            ack = getattr(eng, "acknowledge", None)
            st = ack() if ack is not None else {"running": False}
            self._json(st)
            return
        self._json({"error": "not found"}, code=404)


def serve_ui(engine, host: str, port: int) -> None:
    UIHandler.engine = engine
    httpd = ThreadingHTTPServer((host, port), UIHandler)
    print(f"上位机界面: http://{host}:{port}")
    httpd.serve_forever()


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="实时 CPD 检测 + 上位机界面（基于历史空舱标定）")
    ap.add_argument("--probe", default="probe18k.wav", help="探测音 WAV")
    ap.add_argument("--probe-period", type=int, default=960)
    ap.add_argument("--hw-f-max", type=float, default=18000)
    ap.add_argument("--empty-dirs", nargs="+", default=None,
                    help="历史空舱 WAV/FLAC 目录，递归扫描（默认 demo_empty + demo_empty_noise）")
    ap.add_argument("--calibrate-only", action="store_true", help="只标定，不启动实时与界面")
    ap.add_argument("--recalibrate", action="store_true", help="强制重新标定")
    ap.add_argument("--min-sync-ratio", type=float, default=0.0,
                    help="标定帧同步匹配质量下限（默认 0 放宽，手机录音时钟漂移）")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--sensitivity", type=float, default=1.0)
    ap.add_argument("--mock", action="store_true", help="不打开声卡（仅测试界面）")
    args = ap.parse_args(argv)

    probe_path = ROOT / args.probe
    if not probe_path.exists():
        probe_path = Path(args.probe)
    probe = probe_from_wav(probe_path, args.probe_period, args.hw_f_max)
    cfg = DetectorConfig(use_dispersion_gate=False)

    empty_dirs = ([Path(d) for d in args.empty_dirs] if args.empty_dirs
                  else DEFAULT_EMPTY_DIRS)
    audio_files = scan_audio_files(empty_dirs)
    print(f"空舱标定音频: {len(audio_files)} 段（WAV/FLAC，递归扫描）")
    describe_audio_dirs(empty_dirs)

    # 标定（缺失或强制时）
    profile = load_empty_calibration(probe.band.n_carriers, source="wav")
    if args.recalibrate or profile is None:
        if len(audio_files) < 2:
            print("历史空舱 WAV/FLAC 不足 2 段，无法留一标定")
            print("请核对上述目录；也可先运行 `ls -l <空舱目录>` 确认文件位置和扩展名。")
            return 1
        print(f"开始用历史空舱数据标定（{len(audio_files)} 段）…")
        profile = calibrate_from_recordings(
            audio_files, probe, args.hw_f_max, cfg, write=True
        )
        print(f"标定完成：ḡ 规则={profile.get('gbar_operating_point', {}).get('g_rule')}  "
              f"g_level_threshold={profile.get('g_level_threshold')}")
    else:
        print("已存在空车标定基线，跳过标定（--recalibrate 可强制重标）")

    if args.calibrate_only:
        return 0

    # 实时引擎（延迟导入，避免无 sounddevice 时 import 失败）
    from live_audio import LiveAudioEngine

    engine = LiveAudioEngine(ROOT / "data" / "sessions")
    try:
        engine.start(
            sensitivity=args.sensitivity,
            hw_f_max=args.hw_f_max,
            mock=args.mock,
        )
    except RuntimeError as exc:
        print(f"\n⚠️  {exc}")
        print("   实时采集需要安装：pip install sounddevice")
        print("   界面仍可启动，但会显示「未启动/错误」。")
    except Exception as exc:  # noqa: BLE001
        print(f"\n⚠️  启动实时引擎失败：{exc}")

    print(f"\n实时检测已启动，浏览器打开界面查看有人/空舱结果。Ctrl+C 退出。")
    try:
        serve_ui(engine, args.host, args.port)
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop(wait=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

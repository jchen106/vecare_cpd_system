#!/bin/bash
# ============================================================
# 批量录制脚本：自动录制 40 段双声道激励 + 单声道响应
# 用途：声学无损检测（如门板空腔检测）
# ============================================================
# ---------- 可调参数 ----------
SAMPLE_RATE=48000       # 采样率 (Hz)
DURATION=40             # 每段录音时长（秒）
GAP=2                   # 两轮之间的间隔（秒），让设备复位
PREFIX="dual_man_zuohou" # 文件名前缀
COUNT=40                # 总共录制数量
PLAY_FILE="probe18k.wav"  # 激励信号 WAV 文件
ALSA_DEVICE="plughw:2,0" # ALSA 声卡设备
# ---------- 前置检查 ----------
if [ ! -f "$PLAY_FILE" ]; then
    echo "❌ 错误：激励文件 $PLAY_FILE 不存在！"
    exit 1
fi
# ---------- 主循环 ----------
for i in $(seq -w 1 "$COUNT"); do
    OUTFILE="${PREFIX}${i}.wav"

    # 0. 检查该文件是否已录制过，存在则跳过（支持断点续录）
    if [ -f "$OUTFILE" ]; then
        echo "===== [$i/$COUNT] $OUTFILE 已存在，跳过 ====="
        continue
    fi

    echo "===== [$i/$COUNT] 录制 $OUTFILE ====="

    # 每次录制前先关闭 AGC（自动增益控制），保证响应幅值稳定
    ~/project/agc_close.sh

    # 1. 后台播放激励信号
    aplay -D "$ALSA_DEVICE" -c 2 "$PLAY_FILE" &
    PID=$!
    # 2. 等待扬声器充分发声
    sleep 0.5
    # 3. 前台录制响应（阻塞直到 -d 指定的时长结束）
    arecord -D "$ALSA_DEVICE" -t wav -f S16_LE -r "$SAMPLE_RATE" \
            -c 1 -d "$DURATION" "$OUTFILE"
    # 4. 清理播放进程
    kill "$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
    # 5. 两轮之间等待，释放 ALSA 设备
    sleep "$GAP"
    echo "  ✅ $OUTFILE 完成"
done
echo "============================================"
echo "🎉 全部完成！共录制 $COUNT 个文件。"
echo "============================================"

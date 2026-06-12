"""
Step 1: Real-Time Microphone Input
===================================
Goal    : Capture microphone audio and visualize the time-domain waveform in real time.
Concepts: Sample rate, buffer size, amplitude, RMS, peak hold, dBFS reference levels.
"""

import sounddevice as sd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


# ─────────────────────────────────────────────────────────────
# 오디오 파라미터
# ─────────────────────────────────────────────────────────────
SAMPLE_RATE = 44100   # Hz — 1초에 44,100번 측정 (CD 표준)
BUFFER_SIZE = 1024    # 한 번에 처리할 샘플 수 (~23ms)
CHANNELS    = 1       # mono — 단선율 악기는 채널 하나로 충분
HISTORY     = 4       # 화면에 표시할 버퍼 개수 (4 × 23ms ≈ 92ms)

n_samples = BUFFER_SIZE * HISTORY
time_axis = np.arange(n_samples) / SAMPLE_RATE * 1000  # ms 단위

# 오디오 스레드와 렌더 스레드가 공유하는 버퍼
audio_buffer = np.zeros(n_samples, dtype=np.float32)

# 피크 홀드 상태
peak_hold_value = 0.0
peak_hold_decay = 0.995  # 매 프레임 곱해서 피크가 천천히 내려오게 함


# ─────────────────────────────────────────────────────────────
# 오디오 콜백 — 별도 스레드에서 실행됨
# BUFFER_SIZE개의 샘플이 쌓일 때마다 sounddevice가 자동 호출
# ─────────────────────────────────────────────────────────────
def audio_callback(indata, frames, time, status):
    global audio_buffer
    if status:
        print(f"[audio warning] {status}")
    # 오래된 데이터를 왼쪽으로 밀고 새 데이터를 뒤에 채움 (FIFO 링 버퍼)
    audio_buffer = np.roll(audio_buffer, -frames)
    audio_buffer[-frames:] = indata[:, 0]  # mono이므로 채널 0만 사용


# ─────────────────────────────────────────────────────────────
# 그림 레이아웃 — 위: 파형, 아래: RMS 바
# ─────────────────────────────────────────────────────────────
fig, (ax_wave, ax_rms) = plt.subplots(
    2, 1, figsize=(12, 7),
    gridspec_kw={"height_ratios": [3, 1]}
)
fig.patch.set_facecolor("#1e1e1e")

for ax in (ax_wave, ax_rms):
    ax.set_facecolor("#2d2d2d")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#555555")

fig.suptitle(
    "Step 1: Real-Time Microphone Input  |  Time Domain Waveform",
    color="white", fontsize=13, fontweight="bold"
)

# ─────────────────────────────────────────────────────────────
# 위쪽 패널: 파형
# ─────────────────────────────────────────────────────────────
(line_wave,) = ax_wave.plot(time_axis, audio_buffer, color="#00d4ff", linewidth=0.8)
ax_wave.set_xlim(0, time_axis[-1])
ax_wave.set_ylim(-1.05, 1.05)
ax_wave.set_xlabel("Time (ms)")
ax_wave.set_ylabel("Amplitude")
ax_wave.set_title("Waveform — what the computer sees: air pressure over time")
ax_wave.axhline(0, color="#555555", linewidth=0.5, linestyle="--")
ax_wave.grid(True, alpha=0.2, color="#444444")

# dBFS 기준선과 레이블 — 음량 수준의 기준점
# 0.1 = -20 dBFS, 0.316 = -10 dBFS (10^(-10/20)), 1.0 = 클리핑 한계
DBFS_LEVELS = [
    (0.1,   "-20 dBFS"),
    (0.316, "-10 dBFS"),
    (1.0,   "  0 dBFS (clip)"),
]
for level, label in DBFS_LEVELS:
    ax_wave.axhline( level, color="#ff6666", alpha=0.4, linewidth=0.6, linestyle=":")
    ax_wave.axhline(-level, color="#ff6666", alpha=0.4, linewidth=0.6, linestyle=":")
    ax_wave.text(
        time_axis[-1] * 0.01, level + 0.02, label,
        color="#ff6666", fontsize=7, alpha=0.7
    )

# 클리핑 경고 텍스트 — 신호가 ±0.99 이상이면 표시
clip_text = ax_wave.text(
    0.5, 0.95, "", transform=ax_wave.transAxes,
    color="#ff2222", fontsize=11, fontweight="bold",
    ha="center", va="top"
)

# 피크 홀드 라인 — 최고 진폭을 유지하다가 천천히 내려오는 주황색 선
peak_line = ax_wave.axhline(0, color="#ffaa00", linewidth=1.0, linestyle="-", alpha=0.8)

# 정보 박스 — 현재 오디오 파라미터와 측정값 표시
info_text = ax_wave.text(
    0.01, 0.95, "", transform=ax_wave.transAxes,
    color="#aaaaaa", fontsize=9, verticalalignment="top",
    fontfamily="monospace"
)

# ─────────────────────────────────────────────────────────────
# 아래쪽 패널: RMS 음량 바
# ─────────────────────────────────────────────────────────────
rms_bar = ax_rms.barh(["Volume (RMS)"], [0.0], color="#00ff88", height=0.5)
ax_rms.set_xlim(0, 1.0)
ax_rms.set_xlabel("RMS Amplitude  (0 = silence,  1 = maximum)")
ax_rms.set_title("Volume  —  RMS = sqrt(mean(x^2))")
# noise floor: 이 이하면 사실상 무음으로 판단
ax_rms.axvline(0.01,  color="#ffff00", linewidth=1, linestyle="--", alpha=0.6)
ax_rms.axvline(0.316, color="#ff4444", linewidth=1, linestyle="--", alpha=0.6)
ax_rms.text(0.01,  0.55, "noise floor", color="#ffff00", fontsize=7, alpha=0.7)
ax_rms.text(0.316, 0.55, "-10 dBFS",   color="#ff4444", fontsize=7, alpha=0.7)

rms_label = ax_rms.text(
    0.02, 0, "", color="white", fontsize=10,
    verticalalignment="center", fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])


# ─────────────────────────────────────────────────────────────
# 애니메이션 업데이트 — 메인 스레드에서 ~33fps로 호출됨
# ─────────────────────────────────────────────────────────────
def update(_frame):
    global peak_hold_value

    # 파형 갱신
    line_wave.set_ydata(audio_buffer)

    # 피크 홀드: 새 피크가 더 크면 갱신, 아니면 decay 값으로 천천히 내림
    current_peak = float(np.max(np.abs(audio_buffer)))
    if current_peak > peak_hold_value:
        peak_hold_value = current_peak
    else:
        peak_hold_value *= peak_hold_decay
    peak_line.set_ydata([peak_hold_value, peak_hold_value])

    # 클리핑 감지
    if current_peak >= 0.99:
        clip_text.set_text("CLIPPING")
    else:
        clip_text.set_text("")

    # RMS 계산 및 바 갱신
    rms = float(np.sqrt(np.mean(audio_buffer ** 2)))
    rms_bar[0].set_width(rms)

    # 음량 수준에 따라 색상 변경
    if rms < 0.01:
        rms_bar[0].set_color("#555555")
        status = "SILENCE"
    elif rms < 0.1:
        rms_bar[0].set_color("#00ff88")
        status = "QUIET"
    elif rms < 0.316:
        rms_bar[0].set_color("#ffff00")
        status = "NORMAL"
    else:
        rms_bar[0].set_color("#ff4444")
        status = "LOUD"

    # 레이블이 왼쪽 벽에 붙지 않도록 최소 x 보정
    label_x = max(rms + 0.01, 0.05)
    rms_label.set_x(label_x)
    rms_label.set_text(f"{rms:.4f}  [{status}]")

    # 정보 박스 갱신
    info_text.set_text(
        f"Sample Rate : {SAMPLE_RATE} Hz\n"
        f"Buffer Size : {BUFFER_SIZE} samples  ({BUFFER_SIZE / SAMPLE_RATE * 1000:.1f} ms)\n"
        f"Display     : {n_samples} samples  ({n_samples / SAMPLE_RATE * 1000:.1f} ms)\n"
        f"RMS         : {rms:.5f}\n"
        f"Peak        : {current_peak:.5f}   Hold: {peak_hold_value:.5f}"
    )

    return line_wave, peak_line, clip_text, rms_bar[0], rms_label, info_text


# ─────────────────────────────────────────────────────────────
# 시작
# ─────────────────────────────────────────────────────────────
print("=" * 55)
print("  Step 1: Real-Time Microphone Input")
print("=" * 55)
print(f"  Sample Rate  : {SAMPLE_RATE} Hz")
print(f"  Buffer Size  : {BUFFER_SIZE} samples")
print(f"  Latency      : {BUFFER_SIZE / SAMPLE_RATE * 1000:.1f} ms per chunk")
print(f"  Channels     : {CHANNELS} (mono)")
print("=" * 55)
print("  Play your instrument or speak into the microphone.")
print("  Close the window to stop.")
print("=" * 55)

print("\n[Available audio input devices]")
try:
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            marker = "  <-- default" if i == sd.default.device[0] else ""
            print(f"  [{i}] {d['name']}{marker}")
except Exception as e:
    print(f"  Could not query devices: {e}")

print()

# 오디오 스트림 열기
stream = sd.InputStream(
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    blocksize=BUFFER_SIZE,
    dtype=np.float32,
    callback=audio_callback,
)

with stream:
    ani = animation.FuncAnimation(
        fig, update,
        interval=30,          # ~33 fps
        blit=True,
        cache_frame_data=False,
    )
    plt.show()

print("\nStopped.")

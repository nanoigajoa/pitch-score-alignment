"""
Step 3: Frequency → Note Name + Cents Deviation
=================================================
Goal    : Convert estimated Hz to note name and measure intonation error in cents.
Concepts: 12-TET, MIDI number, cents, log scale, EMA smoothing, intonation zones.

New in this step (on top of Step 2):
  - Cents calculation: how far from the nearest semitone
  - Visual cents meter with intonation zones
  - EMA smoothing: prevents meter from jumping on noisy frames
"""

import threading
from collections import deque

import sounddevice as sd
import numpy as np
import librosa
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyArrowPatch


# ─────────────────────────────────────────────────────────────
# 오디오 파라미터
# ─────────────────────────────────────────────────────────────
SAMPLE_RATE   = 44100
BUFFER_SIZE   = 1024
CHANNELS      = 1
HISTORY       = 4        # 4096 samples = 93ms

FMIN          = 50.0
FMAX          = 4000.0
RMS_THRESHOLD = 0.01
FREQ_DISPLAY_MAX = 3000

n_samples = BUFFER_SIZE * HISTORY
time_axis = np.arange(n_samples) / SAMPLE_RATE * 1000

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# ─────────────────────────────────────────────────────────────
# 공유 상태
# ─────────────────────────────────────────────────────────────
audio_buffer = np.zeros(n_samples, dtype=np.float32)

_f0_lock    = threading.Lock()
_current_f0 = 0.0
_is_voiced  = False
_stop_event = threading.Event()

# 피치 히스토리 (Step 2와 동일)
TRACE_LEN   = int(6 * 33)
pitch_trace = deque([np.nan] * TRACE_LEN, maxlen=TRACE_LEN)

# Cents EMA 스무딩 — 미터가 너무 심하게 떨리는 것을 방지
# alpha 작을수록 느리지만 부드럽다
EMA_ALPHA    = 0.15
smoothed_cents = 0.0


# ─────────────────────────────────────────────────────────────
# Step 3 핵심: Hz → 음표 이름 + Cents 계산
# ─────────────────────────────────────────────────────────────
def hz_to_note_cents(hz):
    """
    주파수(Hz)를 음표 이름과 cents 오차로 변환.

    반환: (note_name, midi_int, cents)
      - note_name : "A4", "C#5" 등
      - midi_int  : MIDI 번호 (정수, 0~127)
      - cents     : -50 ~ +50, 양수=sharp, 음수=flat

    수식:
      midi_f = 12 × log2(f / 440) + 69   ← Hz → MIDI 실수
      midi_i = round(midi_f)              ← 가장 가까운 음
      cents  = (midi_f - midi_i) × 100   ← 오차
    """
    if hz <= 0:
        return "---", 69, 0.0

    midi_f = 12.0 * np.log2(hz / 440.0) + 69.0
    midi_i = int(round(midi_f))
    midi_i = max(0, min(127, midi_i))

    cents     = (midi_f - midi_i) * 100.0  # 항상 -50 ~ +50
    note_name = f"{NOTE_NAMES[midi_i % 12]}{(midi_i // 12) - 1}"

    return note_name, midi_i, float(cents)


def classify_cents(cents):
    """
    Cents 오차 → (판정 문자열, 색상)

    기준:
      ±10  cents  : In Tune    (훈련된 귀의 JND 한계)
      ±25  cents  : Slightly   (일반인도 느끼기 시작하는 수준)
      ±50  cents  : Sharp/Flat (명확히 틀린 음)
    """
    a = abs(cents)
    if a <= 10:
        return "In Tune", "#00ff88"
    elif a <= 25:
        label = "Slightly Sharp" if cents > 0 else "Slightly Flat"
        return label, "#ffff00"
    else:
        label = "Sharp ↑" if cents > 0 else "Flat ↓"
        return label, "#ff4444"


def hz_to_midi_float(hz):
    """피치 히스토리용 — MIDI 실수값 반환."""
    if hz <= 0:
        return np.nan
    return 12.0 * np.log2(hz / 440.0) + 69.0


def compute_spectrum(audio):
    window = np.hanning(len(audio))
    mag    = np.abs(np.fft.rfft(audio * window))
    mag_db = 20 * np.log10(mag + 1e-10)
    freqs  = np.fft.rfftfreq(len(audio), 1.0 / SAMPLE_RATE)
    return freqs, mag_db


# ─────────────────────────────────────────────────────────────
# 오디오 콜백
# ─────────────────────────────────────────────────────────────
def audio_callback(indata, frames, time, status):
    global audio_buffer
    if status:
        print(f"[audio warning] {status}")
    audio_buffer = np.roll(audio_buffer, -frames)
    audio_buffer[-frames:] = indata[:, 0]


# ─────────────────────────────────────────────────────────────
# 피치 추정 스레드 (Step 2와 동일 구조)
# ─────────────────────────────────────────────────────────────
def pitch_worker():
    global _current_f0, _is_voiced
    while not _stop_event.is_set():
        audio_copy = audio_buffer.copy()
        rms = float(np.sqrt(np.mean(audio_copy ** 2)))

        if rms < RMS_THRESHOLD:
            with _f0_lock:
                _current_f0 = 0.0
                _is_voiced  = False
            continue

        try:
            f0_frames = librosa.yin(
                audio_copy.astype(np.float64),
                fmin=FMIN, fmax=FMAX, sr=SAMPLE_RATE,
                frame_length=BUFFER_SIZE,
            )
            valid = f0_frames[(f0_frames >= FMIN) & (f0_frames <= FMAX)]
            if len(valid) > 0:
                with _f0_lock:
                    _current_f0 = float(np.median(valid))
                    _is_voiced  = True
            else:
                with _f0_lock:
                    _current_f0 = 0.0
                    _is_voiced  = False
        except Exception as e:
            print(f"[yin error] {e}")


# ─────────────────────────────────────────────────────────────
# 그림 레이아웃 — 4개 패널
# ─────────────────────────────────────────────────────────────
fig, (ax_wave, ax_spec, ax_meter, ax_info) = plt.subplots(
    4, 1, figsize=(13, 11),
    gridspec_kw={"height_ratios": [1.8, 2.2, 1.5, 1.2]},
)
fig.patch.set_facecolor("#1e1e1e")

for ax in (ax_wave, ax_spec, ax_meter, ax_info):
    ax.set_facecolor("#2d2d2d")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#555555")

fig.suptitle(
    "Step 3: Frequency → Note Name + Cents Deviation",
    color="white", fontsize=13, fontweight="bold"
)

# ── 패널 1: 파형 ──────────────────────────────────────────────
(line_wave,) = ax_wave.plot(
    time_axis, audio_buffer, color="#00d4ff", linewidth=0.8
)
ax_wave.set_xlim(0, time_axis[-1])
ax_wave.set_ylim(-1.05, 1.05)
ax_wave.set_xlabel("Time (ms)")
ax_wave.set_ylabel("Amplitude")
ax_wave.set_title("Waveform")
ax_wave.axhline(0, color="#555555", linewidth=0.5, linestyle="--")
ax_wave.grid(True, alpha=0.2, color="#444444")

note_overlay = ax_wave.text(
    0.99, 0.92, "---", transform=ax_wave.transAxes,
    color="#00ff88", fontsize=20, fontweight="bold",
    ha="right", va="top"
)
hz_overlay = ax_wave.text(
    0.99, 0.60, "--- Hz", transform=ax_wave.transAxes,
    color="#aaaaaa", fontsize=10, ha="right", va="top"
)

# ── 패널 2: 스펙트럼 ──────────────────────────────────────────
freqs_init, spec_init = compute_spectrum(audio_buffer)
freq_mask = freqs_init <= FREQ_DISPLAY_MAX

(line_spec,) = ax_spec.plot(
    freqs_init[freq_mask], spec_init[freq_mask],
    color="#00ff88", linewidth=0.9
)
ax_spec.set_xlim(0, FREQ_DISPLAY_MAX)
ax_spec.set_ylim(-80, 20)
ax_spec.set_xlabel("Frequency (Hz)")
ax_spec.set_ylabel("Magnitude (dB)")
ax_spec.set_title("Spectrum  —  red = F0,  orange = harmonics")
ax_spec.grid(True, alpha=0.2, color="#444444")

OPEN_STRINGS = [
    ("G3", 196.0), ("D4", 293.7), ("A4", 440.0), ("E5", 659.3),
    ("C2", 65.4),  ("G2", 98.0),  ("D3", 146.8), ("A3", 220.0),
]
for name, freq in OPEN_STRINGS:
    if freq <= FREQ_DISPLAY_MAX:
        ax_spec.axvline(freq, color="#334455", linewidth=0.8, alpha=0.7)
        ax_spec.text(freq + 4, 16, name, color="#5577aa", fontsize=6.5, alpha=0.8)

f0_vline = ax_spec.axvline(0, color="#ff4444", linewidth=2.0, alpha=0.0)
N_HARMONICS = 5
harmonic_vlines = [
    ax_spec.axvline(0, color="#ffaa00", linewidth=1.2, linestyle="--", alpha=0.0)
    for _ in range(N_HARMONICS)
]

# ── 패널 3: Cents 미터 (Step 3의 핵심) ───────────────────────
METER_RANGE = 55  # 표시 범위: -55 ~ +55 cents

ax_meter.set_xlim(-METER_RANGE, METER_RANGE)
ax_meter.set_ylim(-1, 1)
ax_meter.set_yticks([])
ax_meter.set_xlabel("cents  (negative = Flat ♭,  positive = Sharp ♯)")
ax_meter.set_title(
    "Cents Meter  —  cents = (midi_float − round(midi_float)) × 100"
)
ax_meter.axvline(0, color="#888888", linewidth=1.2, linestyle="--", alpha=0.7)

# 인토네이션 구역 색상 (정적 배경 — blit에서 배경으로 처리됨)
from matplotlib.patches import Rectangle
zones = [
    (-METER_RANGE, METER_RANGE * 2, "#220000"),  # 전체 배경 (빨강)
    (-25, 50,  "#222200"),                         # 중간 구역 (노랑)
    (-10, 20,  "#002200"),                         # 중앙 구역 (초록)
]
for x_start, width, color in zones:
    ax_meter.add_patch(
        Rectangle((x_start, -0.35), width, 0.7,
                  color=color, alpha=0.6, zorder=1)
    )

# 구역 레이블 (정적)
for x, label in [(-40, "Flat"), (-18, "Slightly\nFlat"),
                  (0, "In\nTune"), (12, "Slightly\nSharp"), (33, "Sharp")]:
    ax_meter.text(x, 0.55, label, color="#888888", fontsize=7,
                  ha="center", va="bottom", alpha=0.8)

# 눈금 표시
for tick in [-50, -25, -10, 0, 10, 25, 50]:
    ax_meter.axvline(tick, color="#444444", linewidth=0.5, alpha=0.5)
    ax_meter.text(tick, -0.72, str(tick), color="#666666",
                  fontsize=7, ha="center")

# 동적 요소: 미터 바늘 (수직선)
meter_needle = ax_meter.axvline(
    0, color="#ffffff", linewidth=3.0, alpha=0.0, zorder=5
)
# 동적 요소: 바늘 끝 점
meter_dot, = ax_meter.plot(
    [0], [0], "o", color="#ffffff", markersize=12, alpha=0.0, zorder=6
)

# cents 수치 텍스트
cents_number = ax_meter.text(
    0, 0.82, "", color="white", fontsize=14, fontweight="bold",
    ha="center", va="center", transform=ax_meter.transAxes
)

# ── 패널 4: 피치 히스토리 트레이스 ───────────────────────────
MIDI_MIN, MIDI_MAX = 48, 88

trace_x = np.arange(TRACE_LEN)
trace_y = np.full(TRACE_LEN, np.nan)

(line_trace,) = ax_info.plot(
    trace_x, trace_y,
    color="#ff9944", linewidth=1.2,
    marker="o", markersize=2, markerfacecolor="#ff9944"
)
ax_info.set_xlim(0, TRACE_LEN - 1)
ax_info.set_ylim(MIDI_MIN - 1, MIDI_MAX + 1)
ax_info.set_xlabel("Time  (scrolls left →)")
ax_info.set_ylabel("MIDI")
ax_info.set_title("Pitch History")
ax_info.grid(True, alpha=0.15, color="#444444")

for m in range(MIDI_MIN, MIDI_MAX + 1):
    if m % 12 == 0:
        ax_info.axhline(m, color="#333355", linewidth=0.5, alpha=0.6)
        ax_info.text(2, m + 0.3, f"C{(m//12)-1}",
                     color="#5555aa", fontsize=7, alpha=0.7)

status_text = ax_info.text(
    0.99, 0.92, "SILENCE",
    transform=ax_info.transAxes,
    color="#555555", fontsize=10, fontweight="bold",
    ha="right", va="top"
)

plt.tight_layout(rect=[0, 0, 1, 0.96])


# ─────────────────────────────────────────────────────────────
# 애니메이션 업데이트
# ─────────────────────────────────────────────────────────────
def update(_frame):
    global smoothed_cents

    with _f0_lock:
        f0     = _current_f0
        voiced = _is_voiced

    # ── 파형 ──
    line_wave.set_ydata(audio_buffer)

    # ── 스펙트럼 ──
    _, mag_db = compute_spectrum(audio_buffer)
    line_spec.set_ydata(mag_db[freq_mask])

    # ── 피치 히스토리 ──
    midi_val = hz_to_midi_float(f0) if voiced else np.nan
    pitch_trace.append(midi_val)
    line_trace.set_ydata(np.array(pitch_trace))

    if voiced and f0 > 0:
        # Step 3 핵심: Hz → 음표 이름 + cents
        note_name, midi_i, raw_cents = hz_to_note_cents(f0)
        label, color = classify_cents(raw_cents)

        # EMA 스무딩 — 미터 떨림 방지
        # 새 음으로 바뀌면 즉시 리셋 (큰 점프 = 음 변화)
        if abs(raw_cents - smoothed_cents) > 40:
            smoothed_cents = raw_cents
        else:
            smoothed_cents = EMA_ALPHA * raw_cents + (1 - EMA_ALPHA) * smoothed_cents

        # 스펙트럼 마커
        f0_vline.set_xdata([f0, f0])
        f0_vline.set_alpha(0.9)
        for i, vline in enumerate(harmonic_vlines):
            h = f0 * (i + 2)
            vline.set_xdata([h, h])
            vline.set_alpha(0.55 if h <= FREQ_DISPLAY_MAX else 0.0)

        # 파형 오버레이
        note_overlay.set_text(note_name)
        note_overlay.set_color(color)
        hz_overlay.set_text(f"{f0:.1f} Hz")

        # 센츠 미터 업데이트
        clamped = max(-METER_RANGE + 2, min(METER_RANGE - 2, smoothed_cents))
        meter_needle.set_xdata([clamped, clamped])
        meter_needle.set_color(color)
        meter_needle.set_alpha(0.9)
        meter_dot.set_xdata([clamped])
        meter_dot.set_color(color)
        meter_dot.set_alpha(0.95)
        cents_sign = "+" if raw_cents > 0 else ""
        cents_number.set_text(f"{cents_sign}{raw_cents:.1f} cents  —  {label}")
        cents_number.set_color(color)

        status_text.set_text("VOICED")
        status_text.set_color("#00ff88")

    else:
        # 무음 또는 unvoiced
        for vline in harmonic_vlines:
            vline.set_alpha(0.0)
        f0_vline.set_alpha(0.0)
        meter_needle.set_alpha(0.0)
        meter_dot.set_alpha(0.0)
        cents_number.set_text("")
        note_overlay.set_text("---")
        note_overlay.set_color("#555555")
        hz_overlay.set_text("--- Hz")

        rms = float(np.sqrt(np.mean(audio_buffer ** 2)))
        s   = "SILENCE" if rms < RMS_THRESHOLD else "UNVOICED"
        c   = "#555555" if rms < RMS_THRESHOLD else "#ffaa00"
        status_text.set_text(s)
        status_text.set_color(c)

        smoothed_cents = 0.0

    return (line_wave, line_spec, line_trace,
            f0_vline, meter_needle, meter_dot,
            note_overlay, hz_overlay, cents_number, status_text,
            *harmonic_vlines)


# ─────────────────────────────────────────────────────────────
# 시작
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("  Step 3: Frequency → Note Name + Cents")
print("=" * 60)
print(f"  Buffer     : {n_samples} samples ({n_samples/SAMPLE_RATE*1000:.0f} ms)")
print(f"  EMA alpha  : {EMA_ALPHA}  (smoothing strength)")
print(f"  In Tune    : ±10 cents")
print(f"  Slightly   : ±10 ~ ±25 cents")
print(f"  Sharp/Flat : beyond ±25 cents")
print("=" * 60)
print("  Play a note and watch the cents meter.")
print("  Try tuning to see the needle move to center.")
print("  Close the window to stop.")
print("=" * 60)
print()

pitch_thread = threading.Thread(target=pitch_worker, daemon=True)
pitch_thread.start()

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
        interval=30,
        blit=True,
        cache_frame_data=False,
    )
    plt.show()

_stop_event.set()
print("\nStopped.")

"""
Step 2: Real-Time Pitch Detection  (Low Latency)
==================================================
Goal    : Detect F0 in real time with low enough latency to follow fast passages.
Concepts: FFT, YIN algorithm, threading, pitch history trace.

Key change from naive approach:
  pYIN (slow, blocking UI) → YIN in separate thread (fast, non-blocking)
"""

import threading
from collections import deque

import sounddevice as sd
import numpy as np
import librosa
import matplotlib.pyplot as plt
import matplotlib.animation as animation


# ─────────────────────────────────────────────────────────────
# 오디오 파라미터
# ─────────────────────────────────────────────────────────────
SAMPLE_RATE = 44100
BUFFER_SIZE = 1024     # 23ms — 피치 스레드 갱신 주기
CHANNELS    = 1
HISTORY     = 4        # 분석 창: 4096 samples = 93ms
                       # 주파수 해상도: 44100/4096 ≈ 10.7 Hz/bin

FMIN = 50.0            # Hz — 첼로 C2 아래
FMAX = 4000.0          # Hz — 바이올린 E7 위
RMS_THRESHOLD   = 0.01 # 이 이하면 무음 판단
FREQ_DISPLAY_MAX = 3000

n_samples = BUFFER_SIZE * HISTORY
time_axis = np.arange(n_samples) / SAMPLE_RATE * 1000  # ms

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# ─────────────────────────────────────────────────────────────
# 공유 버퍼 및 스레드 간 통신
# ─────────────────────────────────────────────────────────────
audio_buffer = np.zeros(n_samples, dtype=np.float32)

# 피치 스레드 → UI 스레드로 결과 전달
_f0_lock    = threading.Lock()
_current_f0 = 0.0
_is_voiced  = False

# 피치 히스토리 — 최근 6초를 30fps로 저장
TRACE_LEN = int(6 * 33)  # ~200 프레임
pitch_trace = deque([np.nan] * TRACE_LEN, maxlen=TRACE_LEN)

_stop_event = threading.Event()


# ─────────────────────────────────────────────────────────────
# 유틸리티
# ─────────────────────────────────────────────────────────────
def hz_to_note(hz):
    if hz <= 0:
        return "---"
    midi = int(round(12 * np.log2(hz / 440.0) + 69))
    midi = max(0, min(127, midi))
    return f"{NOTE_NAMES[midi % 12]}{(midi // 12) - 1}"


def hz_to_midi(hz):
    if hz <= 0:
        return np.nan
    return 12 * np.log2(hz / 440.0) + 69


def compute_spectrum(audio):
    """Hann 윈도우 적용 후 FFT. dB 스케일로 반환."""
    window  = np.hanning(len(audio))
    mag     = np.abs(np.fft.rfft(audio * window))
    mag_db  = 20 * np.log10(mag + 1e-10)
    freqs   = np.fft.rfftfreq(len(audio), 1.0 / SAMPLE_RATE)
    return freqs, mag_db


# ─────────────────────────────────────────────────────────────
# 오디오 콜백 — sounddevice 스레드에서 실행
# ─────────────────────────────────────────────────────────────
def audio_callback(indata, frames, time, status):
    global audio_buffer
    if status:
        print(f"[audio warning] {status}")
    audio_buffer = np.roll(audio_buffer, -frames)
    audio_buffer[-frames:] = indata[:, 0]


# ─────────────────────────────────────────────────────────────
# 피치 추정 스레드 — YIN을 백그라운드에서 지속 실행
#
# pYIN을 UI 스레드에서 돌리면:
#   → pYIN 실행 중 화면이 멈춤 → 빠른 패시지 놓침
#
# YIN을 별도 스레드에서 돌리면:
#   → UI는 항상 30fps 유지
#   → 피치는 CPU가 허락하는 한 빠르게 갱신 (~23ms마다)
# ─────────────────────────────────────────────────────────────
def pitch_worker():
    global _current_f0, _is_voiced

    while not _stop_event.is_set():
        # 현재 버퍼 복사 (오디오 스레드와의 경쟁 조건 최소화)
        audio_copy = audio_buffer.copy()

        rms = float(np.sqrt(np.mean(audio_copy ** 2)))

        if rms < RMS_THRESHOLD:
            with _f0_lock:
                _current_f0 = 0.0
                _is_voiced  = False
            continue

        try:
            # YIN: pYIN보다 10배 이상 빠름
            # 출력: 각 프레임의 F0 배열 (hop_length마다 한 값)
            f0_frames = librosa.yin(
                audio_copy.astype(np.float64),
                fmin=FMIN,
                fmax=FMAX,
                sr=SAMPLE_RATE,
                frame_length=BUFFER_SIZE,
            )

            # 유효 범위 내 값만 사용 (FMIN~FMAX 밖은 추정 실패)
            valid_mask = (f0_frames >= FMIN) & (f0_frames <= FMAX)
            valid_f0   = f0_frames[valid_mask]

            if len(valid_f0) > 0:
                # 중앙값 — 이상값(octave error)에 강함
                f0_estimate = float(np.median(valid_f0))
                with _f0_lock:
                    _current_f0 = f0_estimate
                    _is_voiced  = True
            else:
                with _f0_lock:
                    _current_f0 = 0.0
                    _is_voiced  = False

        except Exception as e:
            print(f"[yin error] {e}")


# ─────────────────────────────────────────────────────────────
# 그림 레이아웃 — 3개 패널
# ─────────────────────────────────────────────────────────────
fig, (ax_wave, ax_spec, ax_trace) = plt.subplots(
    3, 1, figsize=(13, 10),
    gridspec_kw={"height_ratios": [2, 3, 2]},
)
fig.patch.set_facecolor("#1e1e1e")

for ax in (ax_wave, ax_spec, ax_trace):
    ax.set_facecolor("#2d2d2d")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#555555")

fig.suptitle(
    "Step 2: Real-Time Pitch Detection  |  YIN + Separate Thread",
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
ax_wave.set_title("Waveform (Time Domain)")
ax_wave.axhline(0, color="#555555", linewidth=0.5, linestyle="--")
ax_wave.grid(True, alpha=0.2, color="#444444")

# 현재 음표 이름 오버레이
note_overlay = ax_wave.text(
    0.98, 0.92, "---",
    transform=ax_wave.transAxes,
    color="#00ff88", fontsize=22, fontweight="bold",
    ha="right", va="top"
)
hz_overlay = ax_wave.text(
    0.98, 0.65, "--- Hz",
    transform=ax_wave.transAxes,
    color="#aaaaaa", fontsize=11,
    ha="right", va="top"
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
ax_spec.set_title(
    "Spectrum  —  red = F0,  orange dashes = harmonics"
)
ax_spec.grid(True, alpha=0.2, color="#444444")

# 바이올린·첼로 개방현 참조선
OPEN_STRINGS = [
    ("C2", 65.4), ("G2", 98.0), ("D3", 146.8), ("A3", 220.0),
    ("G3", 196.0), ("D4", 293.7), ("A4", 440.0), ("E5", 659.3),
]
for name, freq in OPEN_STRINGS:
    if freq <= FREQ_DISPLAY_MAX:
        ax_spec.axvline(freq, color="#334455", linewidth=0.8, alpha=0.7)
        ax_spec.text(freq + 4, 16, name, color="#5577aa", fontsize=6.5, alpha=0.8)

# F0 마커 (빨강), 배음 마커 (주황)
f0_vline = ax_spec.axvline(0, color="#ff4444", linewidth=2.0, alpha=0.0)
N_HARMONICS = 5
harmonic_vlines = [
    ax_spec.axvline(0, color="#ffaa00", linewidth=1.2, linestyle="--", alpha=0.0)
    for _ in range(N_HARMONICS)
]

# ── 패널 3: 피치 히스토리 트레이스 ───────────────────────────
# 시간에 따른 MIDI 번호 변화 → 빠른 패시지를 눈으로 확인
MIDI_MIN, MIDI_MAX = 48, 88  # C3 ~ E6 (바이올린 + 첼로 실용 범위)

trace_x = np.arange(TRACE_LEN)
trace_y = np.full(TRACE_LEN, np.nan)

(line_trace,) = ax_trace.plot(
    trace_x, trace_y,
    color="#ff9944", linewidth=1.2, marker="o",
    markersize=2.5, markerfacecolor="#ff9944"
)
ax_trace.set_xlim(0, TRACE_LEN - 1)
ax_trace.set_ylim(MIDI_MIN - 1, MIDI_MAX + 1)
ax_trace.set_xlabel("Time  (scrolls left →)")
ax_trace.set_ylabel("MIDI Note")
ax_trace.set_title("Pitch History  —  recent 6 seconds  (fast passages visible here)")
ax_trace.grid(True, alpha=0.2, color="#444444")

# Y축에 음표 이름 표시 (4개 옥타브, C만)
C_MIDIS = [i for i in range(MIDI_MIN, MIDI_MAX + 1) if i % 12 == 0]
for m in C_MIDIS:
    note = f"C{(m // 12) - 1}"
    ax_trace.axhline(m, color="#333355", linewidth=0.5, alpha=0.6)
    ax_trace.text(2, m + 0.3, note, color="#5555aa", fontsize=7, alpha=0.7)

# 상태 텍스트 (오른쪽 상단)
status_text = ax_trace.text(
    0.98, 0.92, "SILENCE",
    transform=ax_trace.transAxes,
    color="#555555", fontsize=11, fontweight="bold",
    ha="right", va="top"
)

plt.tight_layout(rect=[0, 0, 1, 0.96])


# ─────────────────────────────────────────────────────────────
# 애니메이션 업데이트 — 30fps, 블로킹 없음
# ─────────────────────────────────────────────────────────────
def update(_frame):
    # 스레드에서 최신 피치 읽기
    with _f0_lock:
        f0      = _current_f0
        voiced  = _is_voiced

    # ── 파형 갱신 ──
    line_wave.set_ydata(audio_buffer)

    # ── 스펙트럼 갱신 ──
    _, mag_db = compute_spectrum(audio_buffer)
    line_spec.set_ydata(mag_db[freq_mask])

    # ── 히스토리 갱신 ──
    midi_val = hz_to_midi(f0) if voiced else np.nan
    pitch_trace.append(midi_val)
    trace_arr = np.array(pitch_trace)
    line_trace.set_ydata(trace_arr)

    if voiced and f0 > 0:
        # F0 + 배음 마커
        f0_vline.set_xdata([f0, f0])
        f0_vline.set_alpha(0.9)
        for i, vline in enumerate(harmonic_vlines):
            h = f0 * (i + 2)
            if h <= FREQ_DISPLAY_MAX:
                vline.set_xdata([h, h])
                vline.set_alpha(0.55)
            else:
                vline.set_alpha(0.0)

        # 음표 이름 + Hz
        note_name = hz_to_note(f0)
        note_overlay.set_text(note_name)
        note_overlay.set_color("#00ff88")
        hz_overlay.set_text(f"{f0:.1f} Hz")
        status_text.set_text("VOICED")
        status_text.set_color("#00ff88")

    else:
        f0_vline.set_alpha(0.0)
        for vline in harmonic_vlines:
            vline.set_alpha(0.0)
        note_overlay.set_text("---")
        note_overlay.set_color("#555555")
        hz_overlay.set_text("--- Hz")

        rms = float(np.sqrt(np.mean(audio_buffer ** 2)))
        if rms < RMS_THRESHOLD:
            status_text.set_text("SILENCE")
            status_text.set_color("#555555")
        else:
            status_text.set_text("UNVOICED")
            status_text.set_color("#ffaa00")

    return (line_wave, line_spec, line_trace,
            f0_vline, note_overlay, hz_overlay, status_text,
            *harmonic_vlines)


# ─────────────────────────────────────────────────────────────
# 시작
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("  Step 2: Real-Time Pitch Detection  (YIN + Thread)")
print("=" * 60)
print(f"  Buffer       : {n_samples} samples ({n_samples/SAMPLE_RATE*1000:.0f} ms)")
print(f"  Freq. Res.   : {SAMPLE_RATE/n_samples:.1f} Hz/bin")
print(f"  Pitch Range  : {FMIN:.0f} – {FMAX:.0f} Hz")
print(f"  UI Rate      : 30 fps  (non-blocking)")
print("=" * 60)
print("  Play single notes or fast passages.")
print("  Watch the pitch history trace (bottom panel).")
print("  Close the window to stop.")
print("=" * 60)
print()

# 피치 스레드 시작 (daemon=True: 메인 종료 시 자동 종료)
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
        interval=30,           # 33fps — pYIN 제거로 가능해진 속도
        blit=True,
        cache_frame_data=False,
    )
    plt.show()

# 정리
_stop_event.set()
print("\nStopped.")

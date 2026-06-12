"""
Step 7+8: Real-Time Score Comparison  (Simple Nearest-Note Matching)
=====================================================================
목표  : 실시간 피치를 악보의 가장 가까운 음과 매칭한다.
방식  : 순차 상태머신 없이 전역 최근접 음표 탐색만 사용 → 안정성 우선.

레이아웃:
  왼쪽 (큰 패널) : 악보 피아노롤
  오른쪽 위      : 파형
  오른쪽 중간    : Cents 미터
  오른쪽 아래    : 매칭 정보 텍스트
"""

import threading
import time

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import sounddevice as sd
import librosa
from music21 import corpus, tempo as m21_tempo


# ─────────────────────────────────────────────────────────────
# 오디오 파라미터
# ─────────────────────────────────────────────────────────────
SAMPLE_RATE   = 44100
BUFFER_SIZE   = 1024
CHANNELS      = 1
HISTORY       = 4

FMIN          = 50.0
FMAX          = 4000.0
RMS_THRESHOLD = 0.01
EMA_ALPHA     = 0.15

# 매칭 허용 범위 — 넓을수록 더 관대하게 매칭
MATCH_THRESHOLD_CENTS = 70.0   # 반음(100¢)보다 좁게 — F#4↔G#4 혼동 방지

n_samples  = BUFFER_SIZE * HISTORY
time_axis  = np.arange(n_samples) / SAMPLE_RATE * 1000
NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


# ─────────────────────────────────────────────────────────────
# 악보 불러오기
# ─────────────────────────────────────────────────────────────
PIECE_ID = 'bach/bwv66.6'
BPM      = 80

print("=" * 60)
print(f"  Loading score: {PIECE_ID}")

score   = corpus.parse(PIECE_ID)
soprano = score.parts[0]
key_sig = soprano.analyze('key')

for el in score.flatten():
    if isinstance(el, m21_tempo.MetronomeMark) and el.number:
        BPM = el.number
        break

notes_data = []
for element in soprano.flatten().notesAndRests:
    if element.isNote:
        notes_data.append({
            'type'         : 'note',
            'name'         : element.nameWithOctave,
            'midi'         : element.pitch.midi,
            'hz'           : element.pitch.frequency,
            'offset_beat'  : float(element.offset),
            'duration_beat': float(element.duration.quarterLength),
            'measure'      : element.measureNumber,
        })
    elif element.isRest:
        notes_data.append({
            'type'         : 'rest',
            'offset_beat'  : float(element.offset),
            'duration_beat': float(element.duration.quarterLength),
            'measure'      : element.measureNumber,
        })

actual_notes = [n for n in notes_data if n['type'] == 'note']
total_beats  = notes_data[-1]['offset_beat'] + notes_data[-1]['duration_beat']

print(f"  Key: {key_sig}  |  {len(actual_notes)} notes  |  BPM: {BPM}")
print("=" * 60)


# ─────────────────────────────────────────────────────────────
# 공유 상태
# ─────────────────────────────────────────────────────────────
audio_buffer = np.zeros(n_samples, dtype=np.float32)

_f0_lock    = threading.Lock()
_current_f0 = 0.0
_is_voiced  = False
_stop_event = threading.Event()

smoothed_cents = 0.0


# ─────────────────────────────────────────────────────────────
# 유틸리티
# ─────────────────────────────────────────────────────────────
def hz_to_midi_float(hz):
    if hz <= 0:
        return np.nan
    return 12.0 * np.log2(hz / 440.0) + 69.0


def hz_to_note_name(hz):
    if hz <= 0:
        return "---"
    midi_i = int(round(hz_to_midi_float(hz)))
    midi_i = max(0, min(127, midi_i))
    return f"{NOTE_NAMES[midi_i % 12]}{(midi_i // 12) - 1}"


# ─────────────────────────────────────────────────────────────
# 순차 악보 추적 (Sequential Score Following)
#
# 이전 버전의 버그 원인 분석:
#   - voiced 판단이 YIN 품질에 의존 → 연주 중에도 voiced=False 깜박임
#   - 깜박임 → score_follow가 가짜 무음으로 seq_idx를 혼자 전진
#   - 반복음 위치를 이미 지나쳐서 매칭 불가
#
# 이번 수정:
#   - voiced = RMS 기반 (pitch_worker에서 이미 고침) → 깜박임 없음
#   - note_was_matched 플래그 추가 → 실제로 맞는 음을 쳤을 때만 전진
# ─────────────────────────────────────────────────────────────
seq_idx             = 0      # 현재 기대하는 악보 음표 인덱스
last_midi_i         = -1     # 마지막으로 감지된 MIDI 정수값 (온셋 감지용)
current_note_played = False  # 현재 seq_idx 음표를 이미 한 번 쳤는가 (반복음 전진용)
LOOKAHEAD           = 2      # 음을 놓쳤을 때 앞을 탐색할 범위


def score_follow(f0, voiced):
    """
    온셋 기반 순차 악보 추적. (matched_note, cents | None, just_advanced) 반환.

    전진 조건: 오직 '새 음 이벤트'가 감지됐을 때만.
      1. 무음 후 재공격 or 피치 변화 (≥1반음) → is_new_note=True
      2. is_new_note + 현재 기대 음표 일치 + current_note_played=True → 반복음 전진
      3. is_new_note + 현재 기대 음표 불일치 → lookahead로 다음 음 탐색 후 전진

    홀딩만 해서는 절대 전진하지 않는다.
    """
    global seq_idx, last_midi_i, current_note_played

    if seq_idx >= len(actual_notes):
        return None, 0.0, False

    target = actual_notes[seq_idx]

    # 무음: 다음 소리를 새 음으로 인정
    if not voiced or f0 <= 0:
        last_midi_i = -1
        return target, 0.0, False

    midi_f = hz_to_midi_float(f0)
    midi_i = int(round(midi_f))

    # 새 음 감지: 무음 후 첫 소리 or 피치가 1반음 이상 바뀜
    is_new = (last_midi_i == -1 or abs(midi_i - last_midi_i) >= 1)
    last_midi_i = midi_i

    c_target = (midi_f - target['midi']) * 100.0

    # ── 홀딩 중 ───────────────────────────────────────────────
    if not is_new:
        if abs(c_target) <= MATCH_THRESHOLD_CENTS:
            return target, float(c_target), False
        return target, None, False

    # ── 새 음 이벤트 ─────────────────────────────────────────
    if abs(c_target) <= MATCH_THRESHOLD_CENTS:
        if current_note_played:
            # 이미 한 번 친 음을 다시 침 → 반복음 전진
            prev = target['name']
            seq_idx = min(seq_idx + 1, len(actual_notes) - 1)
            new_t   = actual_notes[seq_idx]
            c_new   = (midi_f - new_t['midi']) * 100.0
            # 전진한 위치가 지금 치는 음과 일치하면 played=True로 시작
            current_note_played = abs(c_new) <= MATCH_THRESHOLD_CENTS
            print(f"[ADVANCE repeat] {prev} → {new_t['name']} (idx={seq_idx})")
            return new_t, float(c_new) if current_note_played else 0.0, True
        else:
            # 이 음을 처음 침 → 기록만
            current_note_played = True
            return target, float(c_target), False

    # 현재 기대 불일치 → lookahead로 앞 탐색 후 전진
    for i in range(seq_idx + 1, min(seq_idx + LOOKAHEAD + 1, len(actual_notes))):
        c = (midi_f - actual_notes[i]['midi']) * 100.0
        if abs(c) <= MATCH_THRESHOLD_CENTS:
            prev    = target['name']
            seq_idx = i
            current_note_played = True   # 지금 치는 이 음이 새 위치의 첫 공격
            print(f"[ADVANCE skip ] {prev} → {actual_notes[i]['name']} (idx={seq_idx})")
            return actual_notes[i], float(c), True

    return target, None, False


def classify_cents(cents):
    """cents 값에 따라 (레이블, 색상) 반환"""
    a = abs(cents)
    if a <= 10:
        return "In Tune", "#00ff88"
    elif a <= 25:
        return ("Slightly Sharp" if cents > 0 else "Slightly Flat"), "#ffff00"
    else:
        return ("Sharp  ↑" if cents > 0 else "Flat  ↓"), "#ff4444"


# ─────────────────────────────────────────────────────────────
# 오디오 콜백
# ─────────────────────────────────────────────────────────────
def audio_callback(indata, frames, time_info, status):
    global audio_buffer
    if status:
        print(f"[audio warning] {status}")
    audio_buffer = np.roll(audio_buffer, -frames)
    audio_buffer[-frames:] = indata[:, 0]


# ─────────────────────────────────────────────────────────────
# 피치 추정 스레드
#
# Fix 1: 모든 코드 경로에 time.sleep(0.02) → CPU 과부하 방지
# Fix 2: voiced 판단을 RMS 기반으로만 결정 (YIN 품질 무관)
#         → YIN이 범위 밖 값을 반환해도 voiced=True 유지
# Fix 3: YIN 유효값 없을 때 이전 f0 유지 (0으로 떨어지지 않음)
# ─────────────────────────────────────────────────────────────
def pitch_worker():
    global _current_f0, _is_voiced

    while not _stop_event.is_set():
        audio_copy = audio_buffer.copy()
        rms = float(np.sqrt(np.mean(audio_copy ** 2)))

        # voiced 판단: RMS만 사용
        if rms < RMS_THRESHOLD:
            with _f0_lock:
                _current_f0 = 0.0
                _is_voiced  = False
            time.sleep(0.02)
            continue

        try:
            f0_frames = librosa.yin(
                audio_copy.astype(np.float64),
                fmin=FMIN, fmax=FMAX, sr=SAMPLE_RATE,
                frame_length=BUFFER_SIZE,
            )
            valid = f0_frames[(f0_frames >= FMIN) & (f0_frames <= FMAX)]
            with _f0_lock:
                _is_voiced = True  # RMS > threshold면 항상 voiced
                if len(valid) > 0:
                    _current_f0 = float(np.median(valid))
                # valid 없으면 이전 f0 유지 — 0으로 떨어지지 않음
        except Exception:
            with _f0_lock:
                _is_voiced = True  # 예외 시에도 voiced 유지

        time.sleep(0.02)  # ~50 Hz, CPU 과부하 방지


# ─────────────────────────────────────────────────────────────
# 그림 레이아웃
# ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 9))
gs  = GridSpec(3, 2, figure=fig,
               width_ratios=[3, 1.5],
               height_ratios=[1.5, 1.5, 1],
               hspace=0.45, wspace=0.3)

ax_score = fig.add_subplot(gs[:, 0])   # 왼쪽 전체: 악보 피아노롤
ax_wave  = fig.add_subplot(gs[0, 1])   # 오른쪽 위: 파형
ax_meter = fig.add_subplot(gs[1, 1])   # 오른쪽 중간: cents 미터
ax_info  = fig.add_subplot(gs[2, 1])   # 오른쪽 아래: 매칭 정보

fig.patch.set_facecolor("#1e1e1e")
for ax in (ax_score, ax_wave, ax_meter, ax_info):
    ax.set_facecolor("#2d2d2d")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#555555")

fig.suptitle(
    f"Step 7+8: Real-Time Score Comparison  |  {PIECE_ID}  |  Key: {key_sig}",
    color="white", fontsize=12, fontweight="bold"
)


# ── 악보 피아노롤 (정적 배경) ─────────────────────────────────
midi_vals = [n['midi'] for n in actual_notes]
midi_min  = min(midi_vals) - 2
midi_max  = max(midi_vals) + 2

cmap   = plt.cm.cool
norm_m = lambda m: (m - midi_min) / max(midi_max - midi_min, 1)

# 검은 건반 배경
for m in range(midi_min, midi_max + 1):
    if NOTE_NAMES[m % 12] in ['C#', 'D#', 'F#', 'G#', 'A#']:
        ax_score.axhspan(m - 0.5, m + 0.5, color="#1a1a2e", alpha=0.6)

# 마디 구분선
prev_measure = None
for n in notes_data:
    m_num = n.get('measure')
    if m_num != prev_measure:
        ax_score.axvline(n['offset_beat'], color="#444444",
                         linewidth=0.7, alpha=0.6)
        if m_num:
            ax_score.text(n['offset_beat'] + 0.05, midi_min + 0.2,
                          f"m{m_num}", color="#666666", fontsize=6)
        prev_measure = m_num

# 음표 블록
for n in actual_notes:
    color = cmap(norm_m(n['midi']))
    rect  = mpatches.Rectangle(
        (n['offset_beat'], n['midi'] - 0.42),
        n['duration_beat'] * 0.95, 0.84,
        linewidth=0, facecolor=color, alpha=0.7,
    )
    ax_score.add_patch(rect)
    if n['duration_beat'] >= 0.5:
        ax_score.text(
            n['offset_beat'] + 0.06, n['midi'],
            n['name'], color="white", fontsize=6, va="center", alpha=0.85,
        )

ax_score.set_xlim(0, total_beats)
ax_score.set_ylim(midi_min, midi_max)
ax_score.set_xlabel("Beat")
ax_score.set_ylabel("Pitch (MIDI)")
ax_score.set_title(
    "Score Piano Roll  —  play along: white box = matched note,  "
    "blue dash = your pitch"
)
ax_score.grid(True, axis='x', alpha=0.1, color="#555555")

yticks = [m for m in range(midi_min, midi_max + 1) if m % 12 == 0]
ax_score.set_yticks(yticks)
ax_score.set_yticklabels(
    [f"C{(m // 12) - 1}" for m in yticks], color="white", fontsize=8
)

# ── 동적 요소: 현재 피치 수평 점선 ──────────────────────────
pitch_hline = ax_score.axhline(
    60, color="#00d4ff", linewidth=1.8, linestyle="--", alpha=0.0
)

# ── 동적 요소: 매칭된 음표 하이라이트 박스 ──────────────────
highlight_rect = mpatches.Rectangle(
    (0, 0), 1, 1,
    linewidth=3, edgecolor="#ffffff",
    facecolor="#ffffff", alpha=0.0, zorder=10,
)
ax_score.add_patch(highlight_rect)


# ── 파형 ──────────────────────────────────────────────────────
(line_wave,) = ax_wave.plot(
    time_axis, audio_buffer, color="#00d4ff", linewidth=0.8
)
ax_wave.set_xlim(0, time_axis[-1])
ax_wave.set_ylim(-1.05, 1.05)
ax_wave.set_xlabel("Time (ms)")
ax_wave.set_ylabel("Amplitude")
ax_wave.set_title("Waveform")
ax_wave.axhline(0, color="#555555", linewidth=0.5, linestyle="--")
ax_wave.grid(True, alpha=0.15, color="#444444")


# ── Cents 미터 ────────────────────────────────────────────────
METER_RANGE = 55
ax_meter.set_xlim(-METER_RANGE, METER_RANGE)
ax_meter.set_ylim(-1, 1)
ax_meter.set_yticks([])
ax_meter.set_xlabel("cents  (relative to matched score note)")
ax_meter.set_title("Intonation  —  0 = perfect match with score")
ax_meter.axvline(0, color="#888888", linewidth=1.2, linestyle="--", alpha=0.7)

# 구역 배경 (빨강 → 노랑 → 초록)
for x, w, c in [(-METER_RANGE, METER_RANGE * 2, "#220000"),
                 (-25, 50, "#222200"),
                 (-10, 20, "#002200")]:
    ax_meter.add_patch(mpatches.Rectangle(
        (x, -0.35), w, 0.7, color=c, alpha=0.6, zorder=1
    ))

for tick in [-50, -25, -10, 0, 10, 25, 50]:
    ax_meter.axvline(tick, color="#444444", linewidth=0.5, alpha=0.5)
    ax_meter.text(tick, -0.72, str(tick), color="#666666",
                  fontsize=7, ha="center")

meter_needle = ax_meter.axvline(
    0, color="#ffffff", linewidth=3.0, alpha=0.0, zorder=5
)
meter_dot, = ax_meter.plot(
    [0], [0], "o", color="#ffffff", markersize=10, alpha=0.0, zorder=6
)
cents_label = ax_meter.text(
    0.5, 0.82, "", transform=ax_meter.transAxes,
    color="white", fontsize=12, fontweight="bold", ha="center"
)


# ── 매칭 정보 패널 ────────────────────────────────────────────
ax_info.set_xlim(0, 1)
ax_info.set_ylim(0, 1)
ax_info.axis("off")

target_text = ax_info.text(
    0.05, 0.82, "Target : ---",
    color="#aaaaaa", fontsize=11, va="center"
)
played_text = ax_info.text(
    0.05, 0.55, "Played : ---",
    color="#aaaaaa", fontsize=11, va="center"
)
status_text = ax_info.text(
    0.05, 0.28, "SILENCE",
    color="#555555", fontsize=11, fontweight="bold", va="center"
)
progress_text = ax_info.text(
    0.05, 0.05, f"Notes in score : {len(actual_notes)}",
    color="#666666", fontsize=9, va="center"
)


# ─────────────────────────────────────────────────────────────
# 애니메이션 업데이트 함수
#
# 매 프레임:
#   1. 공유 상태에서 f0, voiced 읽기 (락 사용)
#   2. 파형 갱신
#   3. voiced & f0 > 0:
#      - 피치 수평선 표시
#      - find_nearest_note 호출 → matched, cents
#      - matched 있으면: 하이라이트 박스, cents 미터, 텍스트 갱신
#      - matched 없으면: 박스 숨김, "NO MATCH" 표시
#   4. 무음:
#      - 피치 수평선, 하이라이트 숨김
#      - "SILENCE" 또는 "UNVOICED" 표시
# ─────────────────────────────────────────────────────────────
def update(_frame):
    global smoothed_cents

    # 공유 상태 읽기
    with _f0_lock:
        f0     = _current_f0
        voiced = _is_voiced

    # 파형 갱신
    line_wave.set_ydata(audio_buffer)

    if voiced and f0 > 0:
        played_name = hz_to_note_name(f0)
        midi_f      = hz_to_midi_float(f0)

        # 현재 피치 수평 점선 표시
        pitch_hline.set_ydata([midi_f, midi_f])
        pitch_hline.set_alpha(0.8)

        # 순차 악보 추적
        matched, raw_cents, _ = score_follow(f0, voiced)

        if matched and raw_cents is not None:
            label, color = classify_cents(raw_cents)

            # 하이라이트 박스: 매칭된 음표 위치로 이동
            highlight_rect.set_xy((matched['offset_beat'], matched['midi'] - 0.47))
            highlight_rect.set_width(matched['duration_beat'] * 0.95)
            highlight_rect.set_height(0.94)
            highlight_rect.set_edgecolor(color)
            highlight_rect.set_facecolor(color)
            highlight_rect.set_alpha(0.35)

            # EMA 스무딩 (급격한 점프 방지)
            if abs(raw_cents - smoothed_cents) > 40:
                smoothed_cents = raw_cents
            else:
                smoothed_cents = (EMA_ALPHA * raw_cents
                                  + (1 - EMA_ALPHA) * smoothed_cents)

            # Cents 미터 갱신
            clamped = max(-METER_RANGE + 2, min(METER_RANGE - 2, smoothed_cents))
            meter_needle.set_xdata([clamped, clamped])
            meter_needle.set_color(color)
            meter_needle.set_alpha(0.9)
            meter_dot.set_xdata([clamped])
            meter_dot.set_color(color)
            meter_dot.set_alpha(0.95)
            sign = "+" if raw_cents > 0 else ""
            cents_label.set_text(f"{sign}{raw_cents:.1f}¢   {label}")
            cents_label.set_color(color)

            # 텍스트 갱신
            target_text.set_text(f"Target : {matched['name']}")
            target_text.set_color("#aaaaaa")
            played_text.set_text(f"Played : {played_name}   ({f0:.1f} Hz)")
            played_text.set_color(color)
            status_text.set_text(label)
            status_text.set_color(color)
            progress_text.set_text(f"Progress : {seq_idx} / {len(actual_notes)}")

        else:
            # 소리는 나지만 악보 음과 100¢ 이상 벗어남
            # score_follow는 위에서 이미 호출됨 (matched/raw_cents 결과 사용)
            highlight_rect.set_alpha(0.0)
            meter_needle.set_alpha(0.0)
            meter_dot.set_alpha(0.0)
            cents_label.set_text("")
            target_note_name = matched['name'] if matched else "---"
            target_text.set_text(f"Target : {target_note_name}")
            target_text.set_color("#aaaaaa")
            played_text.set_text(f"Played : {played_name}   ({f0:.1f} Hz)")
            played_text.set_color("#ffaa00")
            status_text.set_text("NO MATCH")
            status_text.set_color("#ffaa00")
            progress_text.set_text(f"Progress : {seq_idx} / {len(actual_notes)}")

    else:
        # 무음 상태 — score_follow 호출해서 무음 전환 감지
        matched_silent, _, _ = score_follow(f0, voiced)
        pitch_hline.set_alpha(0.0)
        highlight_rect.set_alpha(0.0)
        meter_needle.set_alpha(0.0)
        meter_dot.set_alpha(0.0)
        cents_label.set_text("")
        target_note_name = matched_silent['name'] if matched_silent else "---"
        target_text.set_text(f"Target : {target_note_name}")
        target_text.set_color("#aaaaaa")
        played_text.set_text("Played : ---")
        played_text.set_color("#aaaaaa")
        rms = float(np.sqrt(np.mean(audio_buffer ** 2)))
        s   = "SILENCE" if rms < RMS_THRESHOLD else "UNVOICED"
        c   = "#555555" if rms < RMS_THRESHOLD else "#ffaa00"
        status_text.set_text(s)
        status_text.set_color(c)
        progress_text.set_text(f"Progress : {seq_idx} / {len(actual_notes)}")
        smoothed_cents = 0.0

    # blit=True: 변경된 아티스트 모두 반환
    return (line_wave, pitch_hline, highlight_rect,
            meter_needle, meter_dot, cents_label,
            target_text, played_text, status_text, progress_text)


# ─────────────────────────────────────────────────────────────
# 시작
# ─────────────────────────────────────────────────────────────
print(f"\n  Soprano part notes (first 8):")
for n in actual_notes[:8]:
    print(f"    {n['name']:5}  {n['hz']:7.1f} Hz  beat {n['offset_beat']:.1f}")

print(f"\n  Play the soprano melody on your instrument.")
print(f"  White box = matched score note")
print(f"  Blue dashed line = your current pitch")
print(f"  Cents meter = deviation from matched note (not semitone)")
print(f"  Close window to stop.\n")

# 피치 추정 스레드 시작
pitch_thread = threading.Thread(target=pitch_worker, daemon=True)
pitch_thread.start()

# 오디오 스트림 시작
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
        interval=30,           # ~33fps
        blit=True,
        cache_frame_data=False,
    )
    plt.show()

_stop_event.set()
print("\nStopped.")

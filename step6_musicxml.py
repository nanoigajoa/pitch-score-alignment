"""
Step 6: Reading a Score with music21
======================================
Goal    : Parse a score from the music21 corpus and extract a note list.
Concepts: Score hierarchy, Note attributes, offset vs time, static piano roll.

This step is NOT real-time. It reads a score and visualizes it statically.
The notes_data list produced here will be the reference for Step 8 comparison.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from music21 import corpus, tempo as m21_tempo


# ─────────────────────────────────────────────────────────────
# 악보 불러오기
#
# music21 코퍼스에서 바흐 코랄 사용.
# 소프라노 파트 = 단선율 → 바이올린처럼 취급 가능.
# ─────────────────────────────────────────────────────────────
PIECE_ID = 'bach/bwv66.6'
BPM      = 80   # 코퍼스 악보에 빠른 템포가 없으면 이 값 사용

print("=" * 60)
print(f"  Loading: {PIECE_ID}")
print("=" * 60)

score = corpus.parse(PIECE_ID)

# ─────────────────────────────────────────────────────────────
# 악보 구조 탐색 — music21의 계층: Score → Part → Measure → Note
# ─────────────────────────────────────────────────────────────
print(f"\n[Score Structure]")
print(f"  Parts : {len(score.parts)}")
for i, part in enumerate(score.parts):
    note_count = len(part.flatten().notes)
    print(f"    [{i}] {part.partName or f'Part {i}'}  —  {note_count} notes")

# 소프라노 (첫 번째 파트) = 가장 높은 성부 = 주요 선율
soprano = score.parts[0]

# 조성·박자 분석
key_sig  = soprano.analyze('key')
measures = soprano.getElementsByClass('Measure')

print(f"\n[Score Info]")
print(f"  Key        : {key_sig}")
print(f"  Measures   : {len(measures)}")
print(f"  BPM        : {BPM}")

# 실제 템포 표시가 있으면 읽어옴
for el in score.flatten():
    if isinstance(el, m21_tempo.MetronomeMark) and el.number:
        BPM = el.number
        print(f"  BPM (score): {BPM}")
        break


# ─────────────────────────────────────────────────────────────
# 음표 추출
#
# offset : 마디 시작부터의 박자 위치 (4분음표 = 1.0)
# 시간   : offset × (60 / BPM)  → 실제 초 단위
#
# 이 변환이 Step 8에서 실시간 연주와 비교하는 핵심.
# ─────────────────────────────────────────────────────────────
notes_data = []

for element in soprano.flatten().notesAndRests:
    offset_beat = float(element.offset)          # 박자 위치
    offset_sec  = offset_beat * (60.0 / BPM)    # 초 단위 변환

    if element.isNote:
        notes_data.append({
            'type'       : 'note',
            'name'       : element.nameWithOctave,       # 'A4', 'C#5' ...
            'midi'       : element.pitch.midi,            # 69
            'hz'         : round(element.pitch.frequency, 2),
            'offset_beat': offset_beat,
            'offset_sec' : round(offset_sec, 3),
            'duration_beat': float(element.duration.quarterLength),
            'duration_sec' : round(float(element.duration.quarterLength) * 60/BPM, 3),
            'measure'    : element.measureNumber,
        })
    elif element.isRest:
        notes_data.append({
            'type'         : 'rest',
            'name'         : 'rest',
            'midi'         : None,
            'hz'           : None,
            'offset_beat'  : offset_beat,
            'offset_sec'   : round(offset_sec, 3),
            'duration_beat': float(element.duration.quarterLength),
            'duration_sec' : round(float(element.duration.quarterLength) * 60/BPM, 3),
            'measure'      : element.measureNumber,
        })

actual_notes = [n for n in notes_data if n['type'] == 'note']
rests        = [n for n in notes_data if n['type'] == 'rest']

print(f"\n[Extracted]")
print(f"  Notes : {len(actual_notes)}")
print(f"  Rests : {len(rests)}")
print(f"  Total duration: {notes_data[-1]['offset_sec'] + notes_data[-1]['duration_sec']:.1f} sec  ({BPM} BPM)")

print(f"\n[First 12 notes]")
print(f"  {'Name':6} {'MIDI':5} {'Hz':8} {'Offset(beat)':13} {'Offset(sec)':12} {'Dur(beat)':10}")
print(f"  {'-'*60}")
for n in actual_notes[:12]:
    print(f"  {n['name']:6} {n['midi']:5} {n['hz']:8.2f} "
          f"{n['offset_beat']:13.2f} {n['offset_sec']:12.3f} {n['duration_beat']:10.2f}")


# ─────────────────────────────────────────────────────────────
# 시각화 — 정적 피아노롤 + 음역 분포
# ─────────────────────────────────────────────────────────────
fig, (ax_roll, ax_dist) = plt.subplots(
    2, 1, figsize=(14, 8),
    gridspec_kw={"height_ratios": [4, 1.5]},
)
fig.patch.set_facecolor("#1e1e1e")

for ax in (ax_roll, ax_dist):
    ax.set_facecolor("#2d2d2d")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#555555")

fig.suptitle(
    f"Step 6: Score Visualization  —  {PIECE_ID}  (Soprano / Part 0)  |  Key: {key_sig}  BPM: {BPM}",
    color="white", fontsize=12, fontweight="bold"
)

# ── 패널 1: 피아노롤 (정적) ───────────────────────────────────
NOTE_NAMES_SHARP = ['C', 'C#', 'D', 'D#', 'E', 'F',
                    'F#', 'G', 'G#', 'A', 'A#', 'B']

midi_values = [n['midi'] for n in actual_notes]
midi_min    = min(midi_values) - 2
midi_max    = max(midi_values) + 2
total_beats = notes_data[-1]['offset_beat'] + notes_data[-1]['duration_beat']

# 음표 블록 그리기
cmap = plt.cm.plasma
norm_midi = lambda m: (m - midi_min) / (midi_max - midi_min + 1e-9)

for n in actual_notes:
    color = cmap(norm_midi(n['midi']))
    rect  = mpatches.FancyBboxPatch(
        (n['offset_beat'], n['midi'] - 0.42),
        n['duration_beat'] * 0.95,   # 살짝 간격
        0.84,
        boxstyle="round,pad=0.02",
        linewidth=0,
        facecolor=color,
        alpha=0.85,
    )
    ax_roll.add_patch(rect)
    # 노트 이름 (충분히 길면 표시)
    if n['duration_beat'] >= 0.75:
        ax_roll.text(
            n['offset_beat'] + 0.05, n['midi'],
            n['name'], color="white", fontsize=6,
            va="center", alpha=0.9
        )

# 쉼표 표시
for r in rests:
    ax_roll.axvspan(
        r['offset_beat'],
        r['offset_beat'] + r['duration_beat'],
        alpha=0.08, color="#888888"
    )

# 마디 구분선
measure_offsets = sorted(set(n['offset_beat'] for n in notes_data
                             if n['measure'] is not None))
# 각 마디의 첫 음 위치에 세로선
prev_measure = None
for n in notes_data:
    if n['measure'] != prev_measure:
        ax_roll.axvline(n['offset_beat'], color="#555555",
                        linewidth=0.7, alpha=0.6)
        if n['measure'] is not None:
            ax_roll.text(
                n['offset_beat'] + 0.05, midi_min + 0.3,
                f"m{n['measure']}", color="#777777", fontsize=6
            )
        prev_measure = n['measure']

# Y축: MIDI → 음표 이름
ax_roll.set_xlim(0, total_beats)
ax_roll.set_ylim(midi_min, midi_max)
ax_roll.set_xlabel("Beat (quarter note = 1.0)")
ax_roll.set_ylabel("Pitch (MIDI)")
ax_roll.set_title("Piano Roll  —  each rectangle = one note  |  width = duration")
ax_roll.grid(True, axis='x', alpha=0.15, color="#444444")

# Y축 레이블: C음에만 이름 표시
yticks = [m for m in range(midi_min, midi_max + 1) if m % 12 == 0]
ax_roll.set_yticks(yticks)
ax_roll.set_yticklabels(
    [f"C{(m//12)-1}" for m in yticks],
    color="white", fontsize=8
)
# 반음 구분 배경
for m in range(midi_min, midi_max + 1):
    if NOTE_NAMES_SHARP[m % 12] in ['C#', 'D#', 'F#', 'G#', 'A#']:
        ax_roll.axhspan(m - 0.5, m + 0.5, color="#222222", alpha=0.4)

# ── 패널 2: 음역 분포 ──────────────────────────────────────────
# 어떤 음이 몇 번 나오는지 — 연습할 때 중점을 둘 음 파악
midi_counts = {}
for n in actual_notes:
    midi_counts[n['midi']] = midi_counts.get(n['midi'], 0) + 1

sorted_midis  = sorted(midi_counts.keys())
counts        = [midi_counts[m] for m in sorted_midis]
note_labels   = [f"{NOTE_NAMES_SHARP[m%12]}{(m//12)-1}" for m in sorted_midis]
bar_colors    = [cmap(norm_midi(m)) for m in sorted_midis]

bars = ax_dist.bar(range(len(sorted_midis)), counts,
                   color=bar_colors, alpha=0.85)
ax_dist.set_xticks(range(len(sorted_midis)))
ax_dist.set_xticklabels(note_labels, color="white", fontsize=7, rotation=45)
ax_dist.set_ylabel("Count")
ax_dist.set_title("Note Frequency Distribution  —  which notes appear most often")
ax_dist.grid(True, axis='y', alpha=0.2, color="#444444")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# ─────────────────────────────────────────────────────────────
# Step 8에서 사용할 notes_data 요약 출력
# ─────────────────────────────────────────────────────────────
print("\n[notes_data ready for Step 8]")
print(f"  Type: list of {len(notes_data)} dicts")
print(f"  Keys: {list(notes_data[0].keys())}")
print(f"\n  Example (note 0):")
for k, v in actual_notes[0].items():
    print(f"    {k:15}: {v}")

"""
Step 9: DTW Score Following
============================
목표: Dynamic Time Warping으로 연주 시퀀스와 악보를 정렬한다.
      Greedy Matching과 결과를 나란히 비교해서 DTW의 장점을 시각화한다.

이 파일은 마이크 입력 없이 '시뮬레이션 연주'를 사용한다.
→ 알고리즘을 이해하는 것이 목적이기 때문.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from music21 import corpus, tempo as m21_tempo


# ─────────────────────────────────────────────────────────────
# 1. 악보 불러오기 (Step 6과 동일)
# ─────────────────────────────────────────────────────────────
PIECE_ID = 'bach/bwv66.6'
BPM      = 80

print(f"Loading {PIECE_ID}...")
score   = corpus.parse(PIECE_ID)
soprano = score.parts[0]

for el in score.flatten():
    if isinstance(el, m21_tempo.MetronomeMark) and el.number:
        BPM = el.number
        break

actual_notes = []
for el in soprano.flatten().notesAndRests:
    if el.isNote:
        actual_notes.append({
            'name' : el.nameWithOctave,
            'midi' : el.pitch.midi,
            'offset': float(el.offset),
            'dur'  : float(el.duration.quarterLength),
        })

score_midis = np.array([n['midi'] for n in actual_notes])
score_names = [n['name'] for n in actual_notes]

print(f"Score: {len(actual_notes)} notes  |  "
      f"Range: {min(score_midis)}~{max(score_midis)}")
print(f"First 8: {score_names[:8]}")


# ─────────────────────────────────────────────────────────────
# 2. 시뮬레이션 연주 생성
#
# 실제 연주자가 할 법한 실수들을 인위적으로 만들어서
# Greedy와 DTW 알고리즘의 차이를 명확하게 보여준다.
#
# 실수 종류:
#   - 반복음: 같은 음을 두 번 연주 (가장 흔한 경우)
#   - 음정 오류: ±1 반음 벗어남
#   - 음 건너뜀: 한 음을 놓침
# ─────────────────────────────────────────────────────────────
np.random.seed(42)

perf_midis = []
for i, midi in enumerate(score_midis[:16]):  # 앞 16음만 사용 (시각화 편의)
    perf_midis.append(midi)

    # 인덱스 4 (C#5=73): 악보에서 C#5가 0,4,6번에 등장
    # → 반복 추가. Greedy(전역 탐색)는 항상 인덱스 0에 고정되지만
    #   DTW는 시퀀스 흐름을 고려해 인덱스 4에 올바르게 매칭한다.
    if i == 4:
        perf_midis.append(midi)      # C#5 한 번 더 (반복음)

    # 인덱스 9: ±1 반음 오류
    elif i == 9:
        perf_midis[-1] = midi + 1    # A4 → A#4 (반음 높게)

    # 인덱스 12: 건너뜀 (G#4를 놓침)
    elif i == 12:
        perf_midis.pop()             # 방금 추가한 값 제거

perf_midis = np.array(perf_midis)
score_midis_short = score_midis[:16]  # 비교 구간

print(f"\nScore      ({len(score_midis_short):2d}): "
      f"{list(score_midis_short)}")
print(f"Performance({len(perf_midis):2d}): "
      f"{list(perf_midis)}")


# ─────────────────────────────────────────────────────────────
# 3. DTW 알고리즘 구현
#
# 입력: 두 MIDI 시퀀스
# 출력: 비용 행렬, 누적 비용 행렬, 최적 정렬 경로
#
# 비용 함수: cents 거리 (|midi_a - midi_b| × 100)
#   → 음악적으로 의미 있는 거리 척도
# ─────────────────────────────────────────────────────────────
def compute_dtw(query, reference):
    """
    query     : 연주한 MIDI 시퀀스 (N,)
    reference : 악보 MIDI 시퀀스  (M,)

    반환: (cost_matrix, accumulated_cost, warp_path)
      cost_matrix      : N × M, 각 쌍의 cents 거리
      accumulated_cost : N × M, DP로 채운 누적 비용
      warp_path        : [(i, j), ...] 최적 정렬 경로 (좌상단→우하단)
    """
    N, M = len(query), len(reference)

    # 비용 행렬 — cents 단위
    cost = np.abs(np.subtract.outer(query, reference)) * 100.0  # shape (N, M)

    # 누적 비용 행렬 (DP)
    D = np.full((N, M), np.inf)
    D[0, 0] = cost[0, 0]

    # 첫 행·열 초기화
    for i in range(1, N):
        D[i, 0] = D[i-1, 0] + cost[i, 0]
    for j in range(1, M):
        D[0, j] = D[0, j-1] + cost[0, j]

    # DP 채우기
    # D[i][j] = cost[i][j] + min(위, 왼쪽, 대각선)
    for i in range(1, N):
        for j in range(1, M):
            D[i, j] = cost[i, j] + min(D[i-1, j],      # 위 (reference 반복)
                                        D[i, j-1],      # 왼쪽 (query 반복)
                                        D[i-1, j-1])    # 대각선 (1:1 매칭)

    # 역추적 — 우하단에서 좌상단으로
    path = []
    i, j = N - 1, M - 1
    path.append((i, j))

    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            prev = np.argmin([D[i-1, j-1], D[i-1, j], D[i, j-1]])
            if prev == 0:
                i -= 1; j -= 1
            elif prev == 1:
                i -= 1
            else:
                j -= 1
        path.append((i, j))

    path = path[::-1]  # 순방향으로 뒤집기
    return cost, D, path


# ─────────────────────────────────────────────────────────────
# 4. Greedy Matching (Step 7+8의 방식, 비교용)
#
# 각 연주음을 현재 seq_idx부터 순서대로 탐색
# → 반복음 문제: 같은 음이 두 번 나오면 첫 번째에만 매칭
# ─────────────────────────────────────────────────────────────
def greedy_match(query, reference, threshold_cents=150):
    """
    전역 최근접 탐색 — step7_8의 find_nearest_note() 방식.
    위치 기억 없이 악보 전체에서 가장 가까운 음에 매칭한다.

    문제: C#5(73)가 악보 인덱스 0, 4, 6에 있을 때
    연주에서 C#5가 나오면 항상 인덱스 0에 매칭 → 이후 위치 모두 틀어짐.
    """
    alignment = []
    ref_arr = np.array(reference)

    for i, q_midi in enumerate(query):
        dists = np.abs(ref_arr - q_midi) * 100.0
        j     = int(np.argmin(dists))
        if dists[j] <= threshold_cents:
            alignment.append((i, j))
        else:
            alignment.append((i, None))

    return alignment


# ─────────────────────────────────────────────────────────────
# 5. 알고리즘 실행
# ─────────────────────────────────────────────────────────────
cost_matrix, accum_cost, dtw_path = compute_dtw(perf_midis, score_midis_short)
greedy_alignment = greedy_match(perf_midis, score_midis_short)

# DTW 경로를 (query_idx → score_idx) 매핑으로 변환
dtw_mapping = {}
for (i, j) in dtw_path:
    dtw_mapping[i] = j   # 동일 query_idx의 마지막 j가 최종 매핑

print(f"\n[DTW 정렬 결과]")
print(f"  {'Perf':6} {'Perf MIDI':10} {'→ Score':8} {'Score MIDI':10} {'Score Name':12} {'Cents':8}")
print(f"  {'-'*58}")
for i, q_midi in enumerate(perf_midis):
    j        = dtw_mapping.get(i, '?')
    s_midi   = score_midis_short[j] if isinstance(j, int) else '?'
    s_name   = score_names[j]       if isinstance(j, int) else '?'
    cents    = abs(q_midi - s_midi) * 100 if isinstance(j, int) else '?'
    print(f"  [{i:2d}] {q_midi:6}     →  [{j!s:3}] {s_midi!s:6}      "
          f"{s_name!s:12} {cents!s:>6}")

print(f"\n[Greedy 정렬 결과]")
print(f"  {'Perf':6} {'Perf MIDI':10} {'→ Score':8} {'Score MIDI':10} {'Score Name':12} {'Cents':8}")
print(f"  {'-'*58}")
for (i, j) in greedy_alignment:
    q_midi = perf_midis[i]
    s_midi = score_midis_short[j] if j is not None else '?'
    s_name = score_names[j]       if j is not None else 'NO MATCH'
    cents  = abs(q_midi - s_midi) * 100 if j is not None else '?'
    print(f"  [{i:2d}] {q_midi:6}     →  [{j!s:3}] {s_midi!s:6}      "
          f"{s_name!s:12} {cents!s:>6}")


# ─────────────────────────────────────────────────────────────
# 6. 시각화
# ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 10))
fig.patch.set_facecolor("#1e1e1e")

gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)
ax_cost  = fig.add_subplot(gs[0, 0])   # 비용 행렬
ax_accum = fig.add_subplot(gs[0, 1])   # 누적 비용 행렬 + 경로
ax_dtw   = fig.add_subplot(gs[1, 0])   # DTW 정렬 결과
ax_grdy  = fig.add_subplot(gs[1, 1])   # Greedy 정렬 결과

for ax in (ax_cost, ax_accum, ax_dtw, ax_grdy):
    ax.set_facecolor("#2d2d2d")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for sp in ax.spines.values():
        sp.set_edgecolor("#555555")

fig.suptitle(
    f"Step 9: DTW Score Following  |  {PIECE_ID} (first 16 notes)",
    color="white", fontsize=13, fontweight="bold"
)

N = len(perf_midis)
M = len(score_midis_short)

# ── 패널 1: 비용 행렬 ─────────────────────────────────────────
im1 = ax_cost.imshow(cost_matrix, origin='lower', aspect='auto',
                      cmap='hot_r', interpolation='nearest')
plt.colorbar(im1, ax=ax_cost, label="cents")
ax_cost.set_xlabel(f"Score notes (0~{M-1})")
ax_cost.set_ylabel(f"Performance notes (0~{N-1})")
ax_cost.set_title("Cost Matrix  C[i][j] = |perf_midi - score_midi| x 100  (cents)")
ax_cost.set_xticks(range(M))
ax_cost.set_xticklabels(score_names[:M], rotation=45, fontsize=6, color="white")
ax_cost.set_yticks(range(N))
ax_cost.set_yticklabels([f"{m}" for m in perf_midis], fontsize=6, color="white")
# 대각선 (이상적인 1:1 매칭)
diag_len = min(N, M)
ax_cost.plot(range(diag_len), range(diag_len),
             color="#00d4ff", linewidth=1, linestyle="--", alpha=0.5,
             label="ideal 1:1")
ax_cost.legend(fontsize=7, labelcolor="white",
               facecolor="#333333", edgecolor="#555555")

# ── 패널 2: 누적 비용 행렬 + DTW 경로 ────────────────────────
im2 = ax_accum.imshow(accum_cost, origin='lower', aspect='auto',
                       cmap='viridis', interpolation='nearest')
plt.colorbar(im2, ax=ax_accum, label="accumulated cost")

# DTW 최적 경로 표시
path_j = [p[1] for p in dtw_path]
path_i = [p[0] for p in dtw_path]
ax_accum.plot(path_j, path_i, color="#ff4444", linewidth=2.5,
              label="DTW path")

ax_accum.set_xlabel(f"Score notes (0~{M-1})")
ax_accum.set_ylabel(f"Performance notes (0~{N-1})")
ax_accum.set_title("Accumulated Cost  D[i][j]  +  Optimal Warp Path (red)")
ax_accum.set_xticks(range(M))
ax_accum.set_xticklabels(score_names[:M], rotation=45, fontsize=6, color="white")
ax_accum.set_yticks(range(N))
ax_accum.set_yticklabels([f"{m}" for m in perf_midis], fontsize=6, color="white")
ax_accum.legend(fontsize=7, labelcolor="white",
                facecolor="#333333", edgecolor="#555555")


def draw_alignment(ax, query, reference, mapping, title, color_match, color_err):
    """정렬 결과를 피아노롤 스타일로 시각화"""
    q_y = 0.7   # 연주 라인 Y 위치
    s_y = 0.3   # 악보 라인 Y 위치
    spacing = 1.0 / max(len(query), len(reference))

    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title)

    # 악보 음 표시
    for j, (midi, name) in enumerate(zip(reference, score_names[:len(reference)])):
        x = (j + 0.5) / len(reference)
        ax.text(x, s_y, name, ha='center', va='center',
                color='white', fontsize=7,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#444466',
                          edgecolor='#6666aa', alpha=0.9))

    ax.text(-0.07, s_y, "Score:", color="#aaaaaa", fontsize=8, va='center')
    ax.text(-0.07, q_y, "Played:", color="#aaaaaa", fontsize=8, va='center')

    # 연주 음 + 연결선 표시
    drawn_pairs = set()
    for item in mapping:
        if isinstance(item, tuple):
            i, j = item
        else:
            continue

        q_midi = query[i]
        x_q = (i + 0.5) / len(query)

        # 연주 음 표시
        is_repeat = (j, q_midi) in drawn_pairs
        box_color = "#336633" if is_repeat else "#334466"
        ax.text(x_q, q_y, f"{q_midi}", ha='center', va='center',
                color='white', fontsize=7,
                bbox=dict(boxstyle='round,pad=0.2', facecolor=box_color,
                          edgecolor='#aaaaaa', alpha=0.9))

        if j is not None:
            x_s  = (j + 0.5) / len(reference)
            s_m  = reference[j]
            err  = abs(q_midi - s_m) * 100
            col  = color_match if err <= 50 else color_err
            ax.annotate("", xy=(x_s, s_y + 0.08), xytext=(x_q, q_y - 0.08),
                        arrowprops=dict(arrowstyle="-|>", color=col,
                                        lw=1.5, mutation_scale=10))
            drawn_pairs.add((j, q_midi))


# ── 패널 3: DTW 정렬 ──────────────────────────────────────────
# dtw_mapping: {query_idx: score_idx}
dtw_pairs = [(i, dtw_mapping[i]) for i in range(N) if i in dtw_mapping]
draw_alignment(ax_dtw, perf_midis, score_midis_short,
               dtw_pairs,
               "DTW Alignment  — considers full sequence, handles repeats correctly",
               "#00ff88", "#ff4444")

# ── 패널 4: Greedy 정렬 ───────────────────────────────────────
draw_alignment(ax_grdy, perf_midis, score_midis_short,
               greedy_alignment,
               "Greedy Alignment  — global nearest match, repeats always map to index 0",
               "#00ff88", "#ff4444")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

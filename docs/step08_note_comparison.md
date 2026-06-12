# Step 08 — 실시간 음표 비교

> **구현 파일**: `step8_note_comparison.py` (예정)  
> **핵심 질문**: 연주 중인 음이 악보의 어느 음에 해당하는가?

---

## 1. 비교의 두 가지 차원

음표 비교는 두 가지 질문에 동시에 답해야 한다.

```
1. 피치가 맞는가?    A4를 연주해야 하는데 A4를 연주하고 있는가?
2. 타이밍이 맞는가?  지금 이 순간 A4를 연주해야 하는가?
```

이 두 가지를 독립적으로 또는 함께 처리하는 방식에 따라 시스템의 성격이 달라진다.

---

## 2. 방법 A: 피치 우선 매핑

연주자가 내는 음을 먼저 인식하고, 악보에서 가장 가까운 음을 찾는다.

```python
def find_matching_note(played_midi, score_notes, search_window=2):
    """현재 위치 근처 악보 음표에서 피치가 가장 가까운 것을 반환"""
    candidates = score_notes[current_index - search_window :
                             current_index + search_window]
    return min(candidates, key=lambda n: abs(n.midi - played_midi))
```

- **장점**: 템포 변동에 강함, 루바토 연주에 적합
- **단점**: 같은 음이 반복될 때 어느 반복인지 알 수 없음

---

## 3. 방법 B: 시간 우선 매핑

템포와 경과 시간을 기반으로 악보의 현재 위치를 계산한다.

```python
elapsed_time = time.time() - start_time
current_beat = elapsed_time * (bpm / 60)
current_note = find_note_at_beat(score_notes, current_beat)
```

- **장점**: 반복음 구분 가능, 타이밍 피드백 제공 가능
- **단점**: 연주자가 템포를 바꾸면 위치가 어긋남

---

## 4. 방법 C: DTW (Dynamic Time Warping) — 연구 수준

**DTW**: 두 시퀀스를 **탄력적으로 정렬**하는 알고리즘. 시간 축을 구부릴 수 있다.

```
악보:   C4 - D4 - E4 - F4 - G4
연주:   C4 - C4 - D4 - E4 - E4 - F4 - G4
                                   ↑ 느리게 연주
DTW가 이 두 시퀀스를 최적으로 정렬함
```

실제 MIR 연구에서 악보 추적(score following)의 표준 방법이다. librosa에 `dtw()` 함수가 있다.

- **장점**: 템포 변동, 반복, 즉흥 연주까지 처리 가능
- **단점**: 계산량이 많음, 실시간으로 구현하기 복잡

---

## 5. 허용 오차 (Tolerance)

완벽한 음정은 존재하지 않는다. 허용 범위를 정의해야 한다.

| 판단 기준 | 범위 | 이유 |
|----------|------|------|
| In Tune | ±10 cents | 훈련된 귀의 JND(Just Noticeable Difference) |
| Acceptable | ±25 cents | 일반적인 연주 허용 범위 |
| Out of Tune | > ±50 cents | 다음 반음의 절반 이상 벗어남 |

이 값은 **학습 목적에 따라 조정**할 수 있다. 초급자에게는 ±25를 "in tune"으로, 고급자에게는 ±5로 설정하는 적응형 시스템도 연구된다.

---

## 6. 이 단계의 설계 한계

- **온셋 타이밍**: 정확한 음 시작 시점 감지가 어려워서 비교의 시작점이 불안정하다.
- **비브라토 처리**: 의도적인 피치 변동을 오차로 계산하면 안 된다. 비브라토 구간을 별도로 감지하고 평균 피치를 사용해야 한다.
- **DTW 미적용**: Step 8에서는 단순 피치 매핑을 사용한다. 본격적인 악보 추적은 별도 프로젝트 수준의 작업이다.

---

**이전**: [Step 07 — 악보 렌더링](step07_score_rendering.md)  
**다음**: [Step 09 — Cents 계산과 인토네이션](step09_cents.md)

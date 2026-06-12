# Step 09 — Cents 계산과 인토네이션

> **구현 파일**: `step9_cents.py` (예정)  
> **핵심 질문**: 연주자의 음정 오차를 어떻게 정량화하는가?

---

## 1. 왜 Cents인가?

Hz 단위로 오차를 표현하면 옥타브마다 의미가 달라진다.

```
A3 (220Hz) 기준 ±10Hz → 약 ±79 cents
A4 (440Hz) 기준 ±10Hz → 약 ±39 cents
A5 (880Hz) 기준 ±10Hz → 약 ±20 cents
```

같은 10Hz 오차인데 귀에 들리는 정도가 옥타브마다 다르다. Cents는 **어느 옥타브에서도 동일한 지각적 크기**를 나타낸다.

---

## 2. 계산 공식

```python
import numpy as np

def hz_to_cents(f_actual, f_target):
    """
    f_actual: 실제 연주 주파수 (Hz)
    f_target: 목표 주파수 (Hz)
    반환: cents 오차 (양수=sharp, 음수=flat)
    """
    if f_actual <= 0 or f_target <= 0:
        return 0.0
    return 1200 * np.log2(f_actual / f_target)
```

예시:
```python
hz_to_cents(447, 440)  # A4보다 7Hz 높음 → +27.26 cents
hz_to_cents(433, 440)  # A4보다 7Hz 낮음 → -27.85 cents
hz_to_cents(466, 440)  # A#4에 가까움   → +99.84 cents (거의 1 반음)
```

---

## 3. 인토네이션과 JND

**JND (Just Noticeable Difference)**: 사람이 두 음을 "다르다"고 지각하기 위한 최소 차이.

연속적으로 들을 때: ~5 cents  
멜로디 안에서: ~10~15 cents  
화음에서: ~3~5 cents (배음 간섭이 명확하게 들림)

바이올린 교육에서의 실용 기준:
- 독주: ±10 cents 이내
- 오케스트라: ±5 cents 이내 (특히 현악 앙상블)
- 입문 학습: ±25 cents를 목표로

---

## 4. 스무딩과 안정성

실시간 피치는 프레임마다 흔들린다. 직접 cents를 계산하면 미터가 심하게 떨린다.

### 방법 1: 지수 이동 평균 (EMA)

```python
class CentsMeter:
    def __init__(self, alpha=0.15):
        self.alpha = alpha      # 작을수록 느리지만 부드러움
        self.value = 0.0

    def update(self, new_cents):
        self.value = self.alpha * new_cents + (1 - self.alpha) * self.value
        return self.value
```

### 방법 2: 중앙값 필터

최근 N개 값의 중앙값. 갑작스러운 이상값(spike)에 강하다.

```python
from collections import deque
import statistics

buffer = deque(maxlen=7)
buffer.append(new_cents)
stable_cents = statistics.median(buffer)
```

---

## 5. 비브라토 처리

바이올린 비브라토는 피치를 ±30~50 cents 범위에서 주기적으로(5~7 Hz) 변동시킨다. 이것을 "오차"로 처리하면 안 된다.

비브라토 감지 방법:
```
최근 0.5초의 피치 변동이
  - 주기적 (5~8 Hz 주파수 성분 있음) AND
  - 범위가 ±20 cents 이상
→ 비브라토로 판단 → 평균값(중심 피치)만 사용
```

전문 연주 피드백 시스템에서 비브라토 처리는 별도 모듈이 될 정도로 중요하다.

---

## 6. Cents 데이터의 교육적 활용

cents 값을 시간에 따라 기록하면 연습 분석이 가능하다.

```
시간 (초):  0    1    2    3    4    5
Cents:      +5  +12  +8   -3   +2   +1
```

- 연주 초반에 sharp → 긴장으로 인한 활의 압력 과다 가능성
- 지속적으로 flat → 포지션 습관 문제
- 랜덤한 흔들림 → 왼손 안정성 부족

이런 통계적 분석이 Step 10의 피드백 시스템의 기반이 된다.

---

## 7. 이 단계의 설계 한계

- **기준음 고정**: A4 = 440 Hz로 고정. 연주자가 다른 기준을 원할 수 있다.
- **비브라토 미감지**: 단순 EMA 스무딩은 비브라토를 제거하지 않고 감소시킬 뿐이다.
- **프레임 독립 처리**: 각 프레임의 cents를 독립적으로 계산한다. 음의 시작/끝에서 불안정한 값이 나올 수 있다.

---

**이전**: [Step 08 — 실시간 음표 비교](step08_note_comparison.md)  
**다음**: [Step 10 — 피드백 시스템 설계](step10_feedback.md)

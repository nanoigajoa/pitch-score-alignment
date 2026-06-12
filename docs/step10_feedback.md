# Step 10 — 피드백 시스템 설계

> **구현 파일**: `step10_feedback.py` (예정)  
> **핵심 질문**: 분석된 데이터를 연주자에게 어떻게 유용하게 전달하는가?

---

## 1. 피드백의 세 가지 유형

### 즉각 피드백 (Real-time)
연주하는 동안 실시간으로 제공.

```
현재 음: A4   오차: +7 cents   [약간 Sharp]
```

- **장점**: 즉각 교정 가능
- **단점**: 화면을 보면서 연주하면 집중력이 분산됨

### 사후 피드백 (Post-hoc)
연주가 끝난 후 분석 결과 제공.

```
전체 정확도: 73%
문제 구간: 마디 4-6 (평균 -18 cents flat)
비브라토: 마디 8, 12에서 감지됨
```

- **장점**: 연주 집중 방해 없음, 패턴 분석 가능
- **단점**: 즉각 교정 불가

### 청각 피드백 (Auditory)
오차를 소리로 전달. 예: 정확한 음정을 드론(drone)으로 들려주기.

---

## 2. 판단 로직

```python
def classify_intonation(cents):
    """
    cents: 오차 (양수=sharp, 음수=flat)
    반환: (판정, 메시지, 색상)
    """
    abs_cents = abs(cents)

    if abs_cents <= 10:
        return ("IN_TUNE", "In Tune ✓", "green")
    elif abs_cents <= 25:
        direction = "Sharp" if cents > 0 else "Flat"
        return ("SLIGHT", f"Slightly {direction}", "yellow")
    elif abs_cents <= 50:
        direction = "Sharp ↑" if cents > 0 else "Flat ↓"
        return ("OUT", direction, "orange")
    else:
        direction = "Too Sharp ↑↑" if cents > 0 else "Too Flat ↓↓"
        return ("FAR", direction, "red")
```

---

## 3. 연속성 기반 판단

단일 프레임의 cents만으로 판단하면 불안정하다. **일정 시간 지속**된 오차에만 피드백을 준다.

```python
class FeedbackStateMachine:
    def __init__(self, threshold_sec=0.3):
        self.threshold_frames = int(threshold_sec * 44100 / 1024)
        self.current_state = "IN_TUNE"
        self.state_count = 0

    def update(self, cents):
        new_state, _, _ = classify_intonation(cents)

        if new_state == self.current_state:
            self.state_count += 1
        else:
            self.state_count = 0
            self.current_state = new_state

        # 0.3초 이상 같은 상태가 지속될 때만 피드백 활성화
        if self.state_count >= self.threshold_frames:
            return self.current_state
        return None  # 아직 판단 보류
```

---

## 4. MIR 연구에서의 연주 피드백 시스템

현재 연구 트렌드:

| 시스템 | 기관 | 특징 |
|--------|------|------|
| YIN (2002) | IRCAM | 기초 피치 추정 |
| Antescofo | IRCAM | 실시간 악보 추적 |
| EarMaster | 상용 | 음정 훈련 소프트웨어 |
| Tonestimme | 연구 | 성악 피치 피드백 |
| SmartMusic | 상용 | 반주 + 실시간 채점 |

최신 연구 방향:
- **적응형 피드백**: 학습자 수준에 따라 기준 자동 조정
- **멀티모달**: 시각 + 청각 피드백 동시 제공
- **장기 추적**: 여러 번의 연습 세션에 걸친 향상도 분석

---

## 5. 이 프로젝트의 최종 목표와의 연결

이 Step까지 완성하면 아래 파이프라인이 완성된다.

```
마이크 입력 (Step 1)
    ↓
피치 추정 - pYIN/CREPE (Step 2)
    ↓
음표 변환 - Hz → 음이름 (Step 3)
    ↓
실시간 표시 - UI (Step 4)
    ↓
시간 기록 - 피아노롤 (Step 5)
    ↓
악보 읽기 - MusicXML (Step 6)
    ↓
악보 표시 - 렌더링 (Step 7)
    ↓
비교 - 실시간 vs 악보 (Step 8)
    ↓
오차 계산 - Cents (Step 9)
    ↓
피드백 - Flat/Sharp/In Tune (Step 10)
```

이것이 "연습 피드백 시스템"의 MVP(최소 기능 제품)다.

---

## 6. 이 단계 이후 — 더 나아가려면

- **비브라토 분석**: 비브라토의 속도(Hz)와 폭(cents)을 정량화
- **보잉 분석**: 마이크로 업보우/다운보우를 구분 (가속도 센서 활용)
- **앙상블 인토네이션**: 다른 악기와의 화음 분석
- **머신러닝 채점**: 음정 정확도 + 타이밍 + 음색을 종합한 자동 채점 모델

---

**이전**: [Step 09 — Cents 계산](step09_cents.md)  
**처음으로**: [index.md](index.md)

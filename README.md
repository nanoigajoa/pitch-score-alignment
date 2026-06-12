# Real-Time Instrument Pitch Visualizer & Score Alignment

> 악기 연주자가 컴퓨터에게 음정을 설명하려면 무엇이 필요한가?

---

## 프로젝트 배경과 동기

실시간 악기 연주에서 F0를 추정하고, MusicXML 악보와
비교해 cents 단위 음정 오차를 시각화하는 MIR 학습 파이프라인.

컴퓨터가 "낮다"를 이해하려면 연주자의 직관을 계산 가능한 신호로 번역해야 함. F0 추정, 12-TET 수학, cents 단위 거리, Score Following 알고리즘—이 번역 과정의 각 단계를 직접 구현하는 것이 이 프로젝트의 목표임.

작동하는 앱보다 **각 결정에서 왜 그 방법을 선택했는지**를 이해하는 데 집중함. 전체 파이프라인을 10단계로 나누고, 단계마다 기술적 트레이드오프와 한계를 정리함.

---

## 시스템 아키텍처

```
마이크 입력
    │
    ▼
[오디오 콜백 스레드]  sounddevice InputStream
    │  ring buffer: 4096 samples (93ms)
    ▼
[피치 추정 스레드]  librosa YIN  →  F0 (Hz), voiced/unvoiced
    │
    ▼
[메인/UI 스레드]   악보 매칭 + 시각화
    ├─ Hz → MIDI → 음표 이름 + cents 오차
    ├─ FFT 스펙트럼 + 배음 마커
    ├─ score_follow(): 온셋 기반 악보 위치 추적
    └─ matplotlib 실시간 렌더링
```

**멀티스레드 설계 이유**: librosa YIN 연산(~5ms)과 matplotlib 렌더 루프(~30ms)를 같은 스레드에 두면 UI가 버벅임. 오디오 콜백은 OS 스케줄러가 정확한 타이밍을 보장해야 하므로 세 스레드가 완전히 분리되어야 함. 스레드 간 공유 상태는 `threading.Lock`으로 보호함.

---

## 학습 방법론

단계별 구조는 실수를 피하기 위해서가 아니라 **각 단계의 기술적 의존성을 명확히 이해하기 위해** 설계함.

```
Step 1  마이크 입력      → 샘플레이트, 버퍼, ADC, RMS
Step 2  피치 추정        → FFT의 한계, YIN 알고리즘, 스레딩
Step 3  음표 변환        → 12-TET, MIDI, cents, 로그 스케일
Step 4  실시간 UI        → 레이턴시, 렌더링 루프
Step 5  피아노롤         → 시간-피치 공간, 온셋/오프셋
Step 6  MusicXML 파싱   → 악보 데이터 구조, music21
Step 7  악보 렌더링      → 렌더링 파이프라인, 좌표 매핑
Step 8  실시간 비교      → Score Following, 이벤트 감지
Step 9  DTW 구현         → 시퀀스 정렬, 비용 행렬
Step 10 피드백 시스템    → 판단 로직, JND 기준
```

각 단계에는 코드와 별도로 `docs/` 폴더에 이론 문서가 있음. 코드를 작성하기 전에 개념을 먼저 정리하는 방식을 택함.

---

## 기술적 판단과 그 이유

단순 기능 나열 대신, 각 단계에서 **왜 그 방법을 선택했는지** 기록함.

### [피치 추정] pYIN 대신 YIN을 선택한 이유
pYIN은 Viterbi 알고리즘으로 voiced/unvoiced를 확률적으로 판단해 더 정확하지만, 오버헤드가 YIN 대비 10배 이상임. 실시간 시스템에서 피치 추정 스레드가 30fps UI를 따라잡으려면 한 프레임당 ~30ms 예산 안에 들어와야 함. YIN(~5ms)은 이 제약을 만족함. 정확도와 레이턴시의 트레이드오프를 명시적으로 선택.

### [Voiced 감지] YIN 품질 점수 대신 RMS를 사용한 이유
YIN은 자체 품질 임계값(`aperiodicity`)으로 voiced 여부를 판단할 수 있음. 그런데 배음이 강한 현악기에서 YIN이 F0를 잘 추정하면서도 aperiodicity 값이 임계값을 넘을 때가 있었음. 이 경우 실제로 연주 중인데 `_is_voiced=False`가 되어 악보 추적이 초기화되는 버그가 발생함. RMS 임계값은 "소리가 나고 있는가"라는 단순하고 강건한 기준을 제공함.

### [악보 추적] 시간 기반 전진을 제거한 이유
초기 설계에는 "일정 시간(267ms) 이상 같은 음이 유지되면 다음 음으로 자동 전진"하는 로직이 있었음. 문제는 한 번 자동 전진이 발동되면 LOOKAHEAD 점프가 연쇄적으로 일어나 악보 끝까지 도달하는 것이었음. 음악에서 박자 타이밍은 빠르기에 따라 달라지므로, 고정된 ms값은 의미 없음. 온셋(피치 변화 이벤트)만을 트리거로 사용하는 방식이 더 원칙적임.

### [반복음 처리] `current_note_played` 플래그 도입
같은 음표가 연속으로 등장할 때, 단순 피치 비교로는 첫 번째 위치에 계속 매칭됨. 플래그를 두어 "이미 한 번 연주된 음표"를 표시하고, 재공격(무음 후 같은 음)이 감지되면 다음 위치로 전진하게 함. 이는 Score Following 문헌에서 말하는 "note-level event detection"의 단순 구현임.

### [DTW] 직접 구현 vs 라이브러리 사용
`fastdtw`, `dtaidistance` 등 라이브러리를 쓰면 두 줄로 구현됨. 그러나 **비용 행렬과 누적 비용 행렬이 어떻게 채워지는지**, **역추적 경로가 어디서 오는지**를 시각화하는 것이 목적이었으므로 NumPy만으로 처음부터 구현함. 알고리즘의 O(NM) 시간 복잡도와 메모리 제약, 실시간 적용의 한계도 이 과정에서 직접 확인함.

---

## 배운 핵심 개념

### 디지털 오디오 기초

| 개념 | 내용 | 이 프로젝트에서의 의미 |
|------|------|----------------------|
| 나이퀴스트 정리 | fs ≥ 2 × fmax | 44,100 Hz = 20 kHz 상한의 2.2배 |
| 버퍼 크기 | 작을수록 레이턴시↓, CPU↑ | 1024 samples = 23ms 갱신 주기 |
| 분석 창 | 길수록 주파수 해상도↑, 시간 해상도↓ | 4096 samples → 10.7 Hz/bin, 93ms |
| RMS | √(mean(x²)) | 무음 판단의 에너지 기준 |

### 피치 추정의 어려움

FFT 스펙트럼에는 F0와 그 정수 배수(배음)가 함께 나타남. "가장 큰 피크 = F0"가 아닌 이유가 바로 여기 있음. 현악기는 배음이 F0보다 강할 수 있음.

YIN은 신호의 주기성을 자기상관으로 검출함. FFT와 달리 직접 배음 문제를 우회하지만, octave error(실제 F0의 2배 또는 1/2를 반환)가 발생할 수 있음. 이 한계는 CREPE처럼 CNN으로 학습된 모델에서 크게 줄어듦.

### 음악 이론과 수학의 연결

**12-TET (평균율)**: 옥타브를 12등분. 각 반음 = 2^(1/12) 비율. Hz → MIDI 변환 공식의 기반임.

```
midi_f = 12 × log₂(f / 440) + 69
cents  = (midi_f − round(midi_f)) × 100   # 항상 −50 ~ +50
```

**Cents의 의미**: 사람의 음정 인식은 선형이 아닌 로그 스케일임. 440Hz와 441Hz의 차이(2.3 cents)보다 880Hz와 882Hz의 차이(3.9 cents)가 인지적으로는 비슷하게 들리는 이유가 여기 있음. JND(Just Noticeable Difference)는 훈련된 음악가 기준 약 ±5 cents.

### Score Following의 계층

| 방법 | 원리 | 한계 |
|------|------|------|
| Greedy Matching | 현재 피치와 가장 가까운 음표 | 반복음 구별 불가, 위치 개념 없음 |
| 온셋 기반 추적 | 피치 변화 이벤트로 전진 | 레가토(음량 변화 없는 연속) 취약 |
| DTW | 시퀀스 전체를 비교해 정렬 | O(NM), 오프라인만 가능 |
| 온라인 DTW | 온라인 DTW (Sakoe-Chiba band) | 미구현 |

---

## 기술적 도전과 해결 과정

### 도전 1: Voiced 감지 불안정
**문제**: YIN aperiodicity 기반 판단 → 현악기 배음에서 잘못 `False` 반환 → 악보 추적 초기화  
**해결**: Voiced 판단을 YIN 결과와 분리, RMS 임계값으로 독립적으로 판단  
**교훈**: 알고리즘의 내부 품질 점수가 항상 사용하기에 적합한 신호는 아님

### 도전 2: 시간 기반 악보 전진의 연쇄 점프
**문제**: 267ms 홀딩 타이머 → LOOKAHEAD 점프 연쇄 → 악보 끝까지 이동  
**해결**: 시간 기반 전진 완전 제거, 온셋 이벤트만 트리거  
**교훈**: "자동화"는 예상치 못한 상황에서 실패 모드를 증폭시킴

### 도전 3: 반복음 위치 구별
**문제**: 같은 MIDI 번호가 연속으로 나타날 때 항상 첫 번째 위치에 고정  
**해결**: `current_note_played` 상태 플래그로 재공격 이벤트 감지  
**교훈**: 악보 위치는 피치 단독으로 결정할 수 없음. 이벤트 개수도 필요함

---

## 현재 구현의 한계와 개선 방향

| 한계 | 원인 | 개선 방향 |
|------|------|-----------|
| YIN octave error | 배음 강도에 따른 오분류 | CREPE (CNN 기반 F0 추정) |
| 레가토 추적 실패 | 온셋 = 피치 변화에 의존 | 음량 엔벨로프 기반 온셋 감지 |
| 타이밍 분석 없음 | 음정만 측정 | 빠름/늦음 cents-time 분석 |
| 단선율 한정 | 단일 F0 추정 | Basic Pitch (다성음 추정) |
| DTW 오프라인만 가능 | O(NM) 전체 계산 필요 | 온라인 DTW (Sakoe-Chiba band) |
| 정량 평가 부재 | 레이턴시·정확도 실측 없음 | ground truth 대비 cents 오차, 프레임당 처리 시간 측정 |
| 단일 곡 검증 | Bach 코랄 1곡으로만 테스트 | 음역대·빠르기가 다른 곡으로 score_follow() 강건성 확인 |

**Step 10 (피드백 시스템)은 의도적으로 범위에서 제외**: `docs/step10_feedback.md`에 판단 로직 설계는 정리했지만, cents 미터가 이미 실시간 오차 정보를 제공하므로 "잘쳤다/못쳤다" 같은 집계형 피드백은 핵심 파이프라인(F0 → cents → 악보 정렬) 검증 이후의 별도 과제로 남김.

---

## 기술 스택

| 영역 | 라이브러리 | 선택 이유 |
|------|-----------|----------|
| 오디오 입력 | sounddevice | PortAudio 바인딩, 낮은 레이턴시 콜백 |
| 피치 추정 | librosa (YIN) | 빠른 YIN 구현, 연구 레퍼런스 |
| 신호 처리 | numpy, scipy | FFT, 배열 연산 |
| 악보 파싱 | music21 | MusicXML 파싱, MIT 표준 라이브러리 |
| 시각화 | matplotlib | 실시간 animation API |

---

## 프로젝트 구조

```
음정분석/
├── step1_mic_input.py          # 실시간 마이크 입력 + 파형/RMS 시각화
├── step2_pitch_detection.py    # YIN 피치 추정 + 멀티스레드 + 피치 히스토리
├── step3_note_conversion.py    # Hz → 음표 + cents 미터 + EMA 스무딩
├── step6_musicxml.py           # MusicXML 파싱 + 피아노롤 정적 시각화
├── step7_8_score_comparison.py # 실시간 악보 비교 (메인 앱)
├── step9_dtw.py                # DTW vs Greedy — NumPy 직접 구현 + 비교 시각화
├── requirements.txt
└── docs/
    ├── index.md                # 전체 로드맵
    ├── step01_digital_audio.md
    ├── step02_pitch_detection.md
    ├── step03_note_conversion.md
    ├── step04_realtime_ui.md
    ├── step05_piano_roll.md
    ├── step06_musicxml.md
    ├── step07_score_rendering.md
    ├── step08_note_comparison.md
    ├── step09_cents.md
    └── step10_feedback.md
```

---

## 실행 방법

```bash
pip install -r requirements.txt

# 실시간 피치 + 악보 비교 (메인)
python step7_8_score_comparison.py

# DTW 알고리즘 시각화 (마이크 불필요)
python step9_dtw.py
```

---

## 참고 문헌

- Müller, M. (2015). *Fundamentals of Music Processing*. Springer.
- de Cheveigné, A., & Kawahara, H. (2002). YIN, a fundamental frequency estimator for speech and music. *JASA*, 111(4).
- Kim, J. W. et al. (2018). CREPE: A Convolutional Representation for Pitch Estimation. *ICASSP*.
- Mauch, M., & Dixon, S. (2014). pYIN: A Fundamental Frequency Estimator Using Probabilistic Threshold Distributions. *ICASSP*.
- Müller, M., & Ewert, S. (2016). Score-Informed Source Separation for Music Signals. *Dagstuhl Follow-Ups*.
- music21: https://web.mit.edu/music21/
- librosa: https://librosa.org/

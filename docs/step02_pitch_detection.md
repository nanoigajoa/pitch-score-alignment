# Step 02 — 피치 추정 (Pitch Detection)

> **구현 파일**: `step2_pitch_detection.py` (예정)  
> **핵심 질문**: 숫자 배열에서 음높이를 어떻게 꺼내는가?

---

## 1. 피치(Pitch)란 무엇인가?

**피치(Pitch)**: 사람이 지각하는 음높이. 심리음향적(psychoacoustic) 개념.  
**F0 (Fundamental Frequency)**: 신호의 기본 주파수. 물리적 개념.

이 둘은 대부분 일치하지만 항상 같지는 않다. 사람의 뇌는 F0가 실제로 없어도 배음(harmonics)에서 F0를 "유추"한다(missing fundamental 현상). MIR에서 우리는 주로 F0를 추정하고, 이것을 피치라고 부른다.

---

## 2. 왜 어려운가? — 배음 구조

바이올린이 A4(440Hz)를 연주하면, 공기 중에는 **440Hz만 있는 것이 아니다**.

```
F0  = 440 Hz  (기본음, 가장 강함)
2F0 = 880 Hz  (1st harmonic)
3F0 = 1320 Hz (2nd harmonic)
4F0 = 1760 Hz (3rd harmonic)
...
```

스펙트럼에는 여러 주파수 성분이 동시에 나타난다. 단순히 "가장 강한 주파수"를 찾으면 배음을 F0로 오인한다(Octave error).

**음색(Timbre)** 은 이 배음들의 **상대적 세기** 에 의해 결정된다. 같은 A4라도 바이올린, 오보에, 피아노가 다르게 들리는 이유가 여기 있다.

---

## 3. FFT — 컴퓨터가 달팽이관을 흉내 내는 방법

### 시간 영역 → 주파수 영역

Step 1에서 본 파형은 **시간 영역(time domain)** 신호다.  
**FFT(Fast Fourier Transform)** 는 이것을 **주파수 영역(frequency domain)** 으로 변환한다.

```
입력: [0.0, 0.031, 0.062, ...] (1024개의 시간-진폭 값)
출력: {220Hz: 0.1, 440Hz: 0.8, 880Hz: 0.4, ...} (각 주파수의 세기)
```

수학적으로: 신호를 무수히 많은 사인파의 합으로 분해한다.

### 주파수 해상도

```
주파수 해상도 = 샘플레이트 / 버퍼 크기
             = 44100 / 1024
             ≈ 43 Hz
```

버퍼 크기가 1024면 약 43Hz 단위로만 구별할 수 있다. 이것이 문제다.

A4(440Hz)와 A#4(466Hz)의 차이는 26Hz인데, 43Hz 해상도로는 구별이 안 된다.

**해결책**: 버퍼를 더 크게 잡거나, FFT 대신 더 정교한 알고리즘을 쓴다.

---

## 4. 세 가지 피치 추정 알고리즘 비교

### 방법 1: librosa YIN (시간 영역)

**원리**: 자기상관(autocorrelation) 기반. 파형을 자기 자신과 비교해서 가장 잘 맞는 주기를 찾는다.

```
아이디어: 파형을 조금씩 밀어가며 원본과 얼마나 비슷한지 계산
         가장 비슷한 지점의 시간 간격 = 주기 = 1/F0
```

- **장점**: 빠름, CPU만으로 실시간 가능, 설치 간단 (`librosa`)
- **단점**: 노이즈에 약함, 배음이 복잡하면 octave error 발생
- **권장 용도**: 학습, 프로토타입, 단순 단선율

```python
import librosa
f0, voiced, voiced_prob = librosa.pyin(
    audio, fmin=80, fmax=2000, sr=44100
)
```

---

### 방법 2: CREPE (딥러닝, 주파수 영역)

**원리**: CNN이 스펙트럼을 입력받아 F0 확률 분포를 출력한다. 360개의 피치 bin(20~7902 Hz, 약 20 cents 간격)에 대해 각각의 확률을 계산한다.

- **장점**: 정확도 가장 높음, 노이즈에 강함, octave error 거의 없음
- **단점**: GPU 없으면 느림 (CPU에서 ~50ms/chunk), 모델 파일 크기 큼 (~130MB), TensorFlow 의존성
- **권장 용도**: 정확도가 중요한 경우, 오프라인 분석

```python
import crepe
time, frequency, confidence, activation = crepe.predict(
    audio, sr=44100, viterbi=True
)
```

**Viterbi decoding**: 프레임 간 피치가 급격하게 변하지 않도록 부드럽게 연결하는 후처리. 실제 연주에서 피치는 연속적으로 변하기 때문에 유효하다.

---

### 방법 3: Basic Pitch (Spotify)

**원리**: 딥러닝 기반이지만 CREPE보다 가볍다. F0뿐만 아니라 **다성음(polyphony)** 과 **온셋/오프셋** 도 동시에 추정한다.

- **장점**: 다성음 처리 가능, MIDI 파일로 직접 export 가능
- **단점**: 단선율 바이올린에는 과한 기능, librosa/CREPE보다 무거움
- **권장 용도**: 화음 악기, MIDI 변환이 목적인 경우

```python
from basic_pitch.inference import predict
model_output, midi_data, note_events = predict("audio_file.wav")
```

---

## 5. 우리는 무엇을 선택하는가?

**Step 2에서는 librosa pyin을 선택한다.**

이유:
1. 바이올린은 단선율 → 다성음 처리 불필요
2. 학습 목적 → 알고리즘 내부를 이해하기 가장 쉬움
3. CPU 실시간 처리 가능 → GPU 없어도 됨
4. 추후 CREPE와 비교 실험 가능

Step 2 후반부에서 YIN → CREPE로 교체하고 결과를 비교하는 실험을 한다.

---

## 6. 현재 MIR 연구의 트렌드

2020년대 MIR 피치 추정 연구의 흐름:

| 시대 | 방법 | 대표 논문/도구 |
|------|------|--------------|
| 1990s-2000s | 자기상관, cepstrum | YIN (de Cheveigné, 2002) |
| 2010s | 통계적 모델 | pYIN (Mauch, 2014) |
| 2018~ | CNN | CREPE (Kim et al., 2018) |
| 2020~ | Transformer | FCNF0, RMVPE |
| 현재 | 다중 작업 학습 | Basic Pitch, MIRNet |

**pYIN** (probabilistic YIN): librosa가 사용하는 방법. 기존 YIN에 HMM(Hidden Markov Model)을 추가해서 프레임 간 피치 변화를 부드럽게 연결한다.

---

## 7. 이 단계의 설계 한계

- **단프레임 추정**: 각 버퍼를 독립적으로 분석한다. 앞뒤 맥락을 모른다.
- **레이턴시**: pYIN은 버퍼가 완성된 후에야 계산을 시작한다. 최소 1 버퍼(23ms) 지연.
- **무성음 구간**: 활(bow)이 이동하는 순간, 포지션 전환 시 피치가 불안정하다.
- **비브라토**: 의도적인 피치 변동을 "음정 불안정"으로 오인할 수 있다.

---

## 요약 카드

| 알고리즘 | 원리 | 속도 | 정확도 | 우리 선택 |
|---------|------|------|-------|---------|
| librosa pYIN | 자기상관 + HMM | 빠름 | 보통 | Step 2 |
| CREPE | CNN | 느림 | 높음 | 비교 실험 |
| Basic Pitch | 딥러닝 | 중간 | 높음 | 참고용 |

---

**이전**: [Step 01 — 디지털 오디오](step01_digital_audio.md)  
**다음**: [Step 03 — 주파수 → 음표 변환](step03_note_conversion.md)

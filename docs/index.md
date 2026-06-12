# Real-Time Instrument Pitch Visualizer — 이론 가이드

> 각 Step의 코드를 실행하기 전에 해당 이론 문서를 먼저 읽어라.  
> 코드는 이론의 번역이다.

---

## 전체 학습 로드맵

```
소리란 무엇인가?
        │
        ▼
Step 01 │ 디지털 오디오 기초
        │ 샘플레이트 · 버퍼 · 진폭 · ADC
        │
        ▼
Step 02 │ 피치 추정 (Pitch Detection)
        │ FFT · 스펙트럼 · F0 · YIN · CREPE
        │
        ▼
Step 03 │ 주파수 → 음표 변환
        │ 12-TET · MIDI · 옥타브 · cents
        │
        ▼
Step 04 │ 실시간 UI 설계
        │ 레이턴시 · 렌더링 루프 · 상태 관리
        │
        ▼
Step 05 │ 피아노롤 시각화
        │ 시간-피치 공간 · 온셋 · 오프셋
        │
        ▼
Step 06 │ MusicXML 읽기
        │ 악보 데이터 구조 · music21
        │
        ▼
Step 07 │ 악보 렌더링
        │ 렌더링 파이프라인 · 좌표 매핑
        │
        ▼
Step 08 │ 실시간 음표 비교
        │ 정렬 · 타이밍 허용 오차
        │
        ▼
Step 09 │ Cents 계산
        │ 로그 스케일 · 튜닝 · 미분음
        │
        ▼
Step 10 │ 피드백 시스템
        │ 판단 로직 · UX · 연주 피드백 연구
```

---

## 문서 목록

| 파일 | 주제 | 상태 |
|------|------|------|
| [step01_digital_audio.md](step01_digital_audio.md) | 디지털 오디오 기초 | 완료 |
| [step02_pitch_detection.md](step02_pitch_detection.md) | 피치 추정 알고리즘 | 완료 |
| [step03_note_conversion.md](step03_note_conversion.md) | 주파수 → 음표 변환 | 완료 |
| [step04_realtime_ui.md](step04_realtime_ui.md) | 실시간 UI 설계 | 완료 |
| [step05_piano_roll.md](step05_piano_roll.md) | 피아노롤 시각화 | 완료 |
| [step06_musicxml.md](step06_musicxml.md) | MusicXML과 music21 | 완료 |
| [step07_score_rendering.md](step07_score_rendering.md) | 악보 렌더링 | 완료 |
| [step08_note_comparison.md](step08_note_comparison.md) | 실시간 음표 비교 | 완료 |
| [step09_cents.md](step09_cents.md) | Cents 계산과 인토네이션 | 완료 |
| [step10_feedback.md](step10_feedback.md) | 피드백 시스템 설계 | 완료 |

---

## 이 프로젝트의 핵심 질문

코드를 작성할 때마다 이 질문을 스스로에게 던져라.

1. **컴퓨터는 지금 무엇을 보고 있는가?** (데이터 형태)
2. **사람은 어떻게 하는가?** (인지/생리적 메커니즘)
3. **이 둘은 무엇이 다른가?** (그 간극이 알고리즘의 이유)
4. **이 단계의 한계는 무엇인가?** (MIR 연구의 현재 과제)

# Step 06 — MusicXML과 music21

> **구현 파일**: `step6_musicxml.py` (예정)  
> **핵심 질문**: 악보를 컴퓨터는 어떻게 읽는가?

---

## 1. MusicXML이란?

악보는 인쇄된 종이이거나 사람이 읽는 PDF다. 컴퓨터가 "어느 마디에 어떤 음표가 있는가"를 알려면 **구조화된 데이터**가 필요하다.

**MusicXML**: 악보를 XML 형식으로 표현하는 표준. 2004년부터 사실상 업계 표준이 됨.

```xml
<note>
  <pitch>
    <step>A</step>       <!-- 음이름 -->
    <octave>4</octave>   <!-- 옥타브 -->
  </pitch>
  <duration>4</duration> <!-- 길이 -->
  <type>quarter</type>   <!-- 음표 종류 -->
</note>
```

Finale, Sibelius, MuseScore 등 대부분의 악보 소프트웨어가 MusicXML을 내보낼 수 있다.

---

## 2. music21 라이브러리

**music21**: MIT에서 개발한 파이썬 음악 분석 라이브러리.

```python
from music21 import corpus, converter

# 악보 불러오기
score = converter.parse("my_score.xml")

# 모든 음표 순서대로
for note in score.flatten().notes:
    print(note.pitch.nameWithOctave)  # "A4", "C5", ...
    print(note.offset)                # 마디 내 위치 (박자 단위)
    print(note.duration.quarterLength) # 길이 (4분음표 기준)
```

---

## 3. 악보의 시간 구조

악보에서 음표의 위치는 **박자(beat)** 단위로 표현된다. 이것을 실제 시간(초)으로 변환하려면 **템포(BPM)** 가 필요하다.

```
offset (beat) × (60 / BPM) = 시간 (초)

예: offset = 2.0, BPM = 120
   시간 = 2.0 × (60/120) = 1.0초
```

실시간 비교에서는 이 변환이 핵심이다. 연주자의 실제 템포가 악보의 표기 템포와 다를 수 있기 때문에, **동적 템포 추정**이 필요한 경우도 있다.

---

## 4. 악보 데이터 구조 이해

music21의 계층 구조:

```
Score
└── Part (악기 파트)
    └── Measure (마디)
        ├── Note (음표)
        │   ├── pitch: Pitch 객체
        │   ├── duration: Duration 객체
        │   └── offset: float (박자 위치)
        ├── Rest (쉼표)
        └── Chord (화음, 다성음)
```

바이올린 독주 악보는 보통 `Score → Part[0] → Measure → Note`의 구조다.

---

## 5. 실용 예시

```python
from music21 import converter

score = converter.parse("twinkle.xml")
part  = score.parts[0]  # 첫 번째 (유일한) 파트

notes_list = []
for measure in part.getElementsByClass("Measure"):
    for note in measure.notes:
        notes_list.append({
            "name"    : note.pitch.nameWithOctave,   # "A4"
            "midi"    : note.pitch.midi,              # 69
            "offset"  : float(note.offset),           # 박자 위치
            "duration": float(note.duration.quarterLength),
        })
```

이렇게 만든 `notes_list`가 Step 8에서 실시간 연주와 비교하는 **참조 데이터**가 된다.

---

## 6. 이 단계의 설계 한계

- **템포 고정**: 실제 연주에서 rubato(자유로운 속도 변화)가 있으면 비교가 어려워진다.
- **반복 기호 미처리**: 반복(repeat), 다카포(D.C.), 달세뇨(D.S.) 등을 music21이 자동으로 펼치지 않는다.
- **다성음 미지원**: 바이올린 독주는 보통 단선율이지만, 더블스탑(두 줄 동시)은 화음으로 표시된다.

---

**이전**: [Step 05 — 피아노롤 시각화](step05_piano_roll.md)  
**다음**: [Step 07 — 악보 렌더링](step07_score_rendering.md)

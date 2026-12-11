# 🏗️ T1 Tower RL Bot (WebGL2 Buffer Hooking & PPO Agent)

> **Godot 4 WebGL2 렌더링 파이프라인 역공학(Buffer Hooking)과 Sim-to-Real 보정 PPO 강화학습을 결합하여, 최고 속도 2,000 px/s 환경에서 300층 이상(올 퍼펙트)을 달성하는 초저지연 브라우저 자율주행 AI 에이전트**

---

## 📌 프로젝트 개요

기존 픽셀 기반(OpenCV/OCR) 게임 봇은 고층 구간의 화려한 배경 이펙트(무지개, 비행기, 카메라 스크롤)와 프레임 지연에 취약합니다. 이를 극복하기 위해 본 프로젝트는 **브라우저의 `WebGL2RenderingContext.prototype.bufferSubData`를 직접 후킹**하여 GPU로 전송되는 버텍스 데이터에서 블록의 기하학적 좌표(`cx, cy, w, h`)를 0ms 지연으로 추출하고, 실전 물리 엔진 오차를 반영해 학습한 **PPO(Proximal Policy Optimization) 신경망 가중치를 순수 JavaScript로 이식**해 브라우저 단독으로 구동되도록 구현했습니다.

### ✨ 주요 성과
* **Zero-Overhead 상태 추출:** 이미지 캡처 없이 WebGL2 정점 버퍼(`ARRAY_BUFFER`)에서 직접 블록 좌표를 역산 (`h = 26.0 ± 0.4px` 기하학 필터링).
* **배경/UI 노이즈 완벽 격리:** `queueMicrotask`를 활용해 한 프레임 내 다중 드로우 콜 중 실제 블록 배치(`batches[1]`)만 분리하고, 층별(`cy`) 최대 너비 병합으로 장식 파츠 오인식 차단.
* **초고속 구간 제어:** 최고 속도 `2,000 px/s`(프레임당 `~30.2px` 이동) 및 입력 지연 `2ms` 환경에서 연속 퍼펙트 판정으로 **300층 돌파**.

---

## 📂 디렉토리 구조

```text
t1-tower-rl-bot/
├── README.md               # 프로젝트 아키텍처 및 트러블슈팅 문서
├── requirements.txt        # Python 의존성 패키지 목록
├── env.py                  # 실측 물리 및 지터(Jitter)가 반영된 Gymnasium 강화학습 환경
├── train.py                # Stable-Baselines3 PPO 학습 및 검증 스크립트
├── export_js.py            # PyTorch 정책망 가중치 추출 및 브라우저 봇 JS 번들러
└── browser_bot.js          # 브라우저 콘솔에 주입하는 독립 실행형 AI 에이전트 (자동 생성)
```

---

## 🧠 시스템 아키텍처

```text
[Godot 4 WebGL2 Engine]
       │  gl.bufferSubData(ARRAY_BUFFER, ...)
       ▼
[JS WebGL2 Hook & Batch Isolator] ──► queueMicrotask로 프레임 내 batches[1] 격리
       │
       ▼
[Geometry Row Extractor] ───────────► 월드 좌표 변환 ─► h=26.0±0.4 필터 ─► cy 층별 병합
       │
       ▼
[State Normalizer (6-Dim Obs)] ─────► [dx, vx_norm, w_norm, prev_dx, dt_norm, latency_norm]
       │
       ▼
[Pure JS MLP Policy (64x64 Tanh)] ──► Action 0 (대기) / Action 1 (Spacebar 투하)
```

---

## 🛠️ 핵심 트러블슈팅 (Engineering Logs)

### 1. 고층(15층~20층) 테마 변경 및 배경 오브젝트 간섭 해결
* **문제:** 15층 이후 블록이 여러 장식 조각(테두리, 창문 등)으로 분할 렌더링되고, 20층부터 배경 배치(`batches[0]`)에 비행기·무지개 오브젝트가 추가되면서 오인식 발생.
* **해결:**
  1. `queueMicrotask`로 한 프레임의 `bufferSubData` 호출을 수집한 뒤 실제 사옥이 그려지는 **`batches[1]`만 단독 추출**.
  2. 추출된 사각형들을 `cy` 좌표(`±2.0px`) 기준으로 그룹화한 뒤, 각 층에서 **너비(`w`)가 가장 큰 사각형만 본체로 채택**하여 내부 장식 조각 제거.
  3. `cy` 상한 제한을 해제하여 카메라 스크롤 이후 고층 좌표(`cy < 100`)까지 연속 추적.

### 2. Sim-to-Real 물리 갭(최고 속도 2,000

https://github.com/user-attachments/assets/5ef3e04b-bc0e-4a84-89e0-5db4406887c9

 px/s & 프레임 지터) 보정
* **문제:** 초기 시뮬레이터(`MAX_SPEED = 630`)로 학습된 모델이 실전 30~40층 구간(`1,395 ~ 1,812 px/s`)에서 미학습 속도 입력을 받아 타이밍 붕괴.
* **해결:**
  1. 실전 로그를 기반으로 `env.py`의 가속 곡선 및 최고 속도 상한을 `1,850 px/s`로 확장.
  2. 브라우저 `performance.now()` 측정 시 발생하는 미세 시간 오차(Jitter)와 60~144Hz 가변 주사율을 학습 환경의 관측 노이즈(`obs_vx`)에 직접 주입하여 실전 안정성 확보.

---

## 🚀 실행 방법

### 1. 환경 설치 및 모델 학습
```bash
pip install -r requirements.txt
python train.py
```

### 2. 브라우저용 AI 봇 빌드
학습이 완료되면 `t1_ppo_final.zip`에서 신경망 가중치를 추출해 순수 JS 파일(`browser_bot.js`)을 생성합니다.
```bash
python export_js.py
```

### 3. 웹 게임 적용
1. 브라우저에서 게임을 실행하고 개발자 도구(`F12` $\rightarrow$ `Console`)를 엽니다.
2. `browser_bot.js`의 전체 내용을 복사하여 콘솔에 붙여넣고 `Enter`를 누릅니다.
3. 화면 상단 HUD에서 **지연 시간(`2ms` 권장)**을 맞춘 뒤 게임을 시작합니다.

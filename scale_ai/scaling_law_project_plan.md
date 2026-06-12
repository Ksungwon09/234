# 🚀 AI 에이전트 구동용 Scaling Law 검증 프로젝트 계획서
> **대상 도메인:** Mini-GPT 기반 '텍스트 액션 생성 및 시뮬레이션 (Mini-TextRPG)'  
> **설계 목적:** 이 문서를 LLM(또는 AI 에이전트)에 컨텍스트로 입력하면, 에이전트가 전체 프로젝트 디렉토리를 이해하고 각 단계별 소스 코드를 에러 없이 자동으로 생성할 수 있도록 완벽하게 구조화된 프롬프트 겸용 개발 명세서입니다.

---

## 🛠️ [공통] 기술 스택 및 개발 환경 명세
AI 에이전트는 코드를 생성할 때 다음 버전을 기준으로 종속성을 관리해야 합니다.
- **주 사용 언어:** Python 3.10+
- **핵심 프레임워크:** PyTorch 2.0+ (Cuda 11.8+ 또는 Apple Silicon MPS 지원)
- **모니터링 및 시각화:** Weights & Biases (WandB), Matplotlib, NumPy
- **토크나이저:** Tiktoken (또는 Character-level custom tokenizer)
- **베이스 아키텍처:** Andrej Karpathy의 `nanoGPT` 개조형 디코더 전용 트랜스포머 (Decoder-Only Transformer)

---

## 📂 1. 전체 디렉토리 구조 (Directory Structure)
AI 에이전트는 프로젝트 루트 폴더에서 다음 구조를 강제하여 파일을 생성해야 합니다.

```text
scaling-law-textrpg/
├── config/
│   ├── train_tiny.py
│   ├── train_small.py
│   ├── train_medium.py
│   └── train_large.py
├── data/
│   └── textrpg/
│       ├── input.txt            # 원본 TextRPG 로그 데이터 (또는 셰익스피어/위키)
│       ├── prepare.py           # 데이터 전처리 및 토큰화 스크립트
│       ├── train.bin            # 토큰화된 학습 데이터 (바이너리)
│       └── val.bin              # 토큰화된 검증 데이터 (바이너리)
├── models/
│   ├── __init__.py
│   └── model.py                 # GPT 아키텍처 구조 정의 (nanoGPT 기반)
├── utils/
│   ├── __init__.py
│   ├── logger.py                # WandB 및 로깅 유틸리티
│   └── plot.py                  # Scaling Law 분석용 Log-Log Plot 시각화 스크립트
├── train.py                     # 혼합 정밀도 및 그레디언트 누적이 포함된 메인 학습 스크립트
├── sample.py                    # 학습 완료된 모델 추론 및 발현 현상(Emergence) 테스트 스크립트
├── requirements.txt             # 의존성 패키지 목록
└── README.md                    # 프로젝트 가이드
```

---

## 📊 2. 모델 크기 및 스케일링 실험 설계 (하이퍼파라미터 테이블)
Chinchilla Scaling Law에 따라 파라미터 수($N$)의 증가율과 데이터 토큰 수($D$)의 증가율을 매칭하여 실험 세팅을 아래와 같이 자동화합니다.

| 모델 레벨 | 임베딩 차원 ($d_{model}$) | 레이어 수 ($n_{layer}$) | 헤드 수 ($n_{head}$) | 컨텍스트 크기 (Block Size) | 총 파라미터 ($N$) | 목표 데이터양 ($D$) | 예상 학습 시간 (단일 GPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tiny** | 64 | 2 | 2 | 64 | **약 0.1M (10만)** | **10,000 토큰** | 약 5분 |
| **Small** | 128 | 4 | 4 | 128 | **약 0.8M (80만)** | **50,000 토큰** | 약 15분 |
| **Medium** | 256 | 6 | 8 | 256 | **약 4.5M (450만)** | **200,000 토큰** | 약 1시간 |
| **Large** | 512 | 8 | 8 | 512 | **약 25M (2500만)** | **1,000,000 토큰** | 약 4~5시간 |

> **⚠️ AI 에이전트 지침:** 각 모델 레벨에 대응하는 `config/train_[level].py` 구성 파일을 자동 생성할 때 위 테이블의 수치를 엄격히 반영하시오.

---

## 🏃‍♂️ 3. 주차별 상세 실행 계획 및 AI 에이전트용 구현 명세

### 📅 1주차: 데이터 파이프라인 구축 및 Baseline 테스트
- **목표:** 원본 텍스트 데이터를 토큰화하고 binary 포맷으로 저장하며, `Tiny` 모델로 전체 파이프라인의 엔드투엔드(End-to-End) 작동 여부를 검증한다.

#### 📄 [AI 에이전트 프롬프트] `data/textrpg/prepare.py` 구현 지침
```text
프롬프트:
PyTorch와 tiktoken(또는 character-level 인코더)를 활용하여 `data/textrpg/prepare.py` 코드를 작성하라.
이 스크립트는 다음 기능을 수행해야 한다:
1. `input.txt` 파일을 읽어와 train 데이터(90%)와 val 데이터(10%)로 분할한다.
2. Character-level 토크나이저를 구현하여 고유 문자를 ID로 매핑하는 `encode`와 `decode` 함수를 포함하라. (또는 gpt2 구조의 tiktoken 인코더 선택 적용 가능하도록 분기)
3. 토큰화된 데이터를 np.uint16 형태로 변환한 뒤, `train.bin`과 `val.bin` 파일로 저장하라.
4. 전처리가 끝나면 총 토큰 수와 Vocab Size를 터미널에 출력하라.
```

---

### 📅 2주차: 본 실험 및 WandB 연동 자동화 (The Scaling Runs)
- **목표:** 4가지 스케일의 모델을 순차적으로 학습시키며, 실시간 Loss 데이터 및 연산량(Flops) 지표를 WandB에 기록한다.

#### 📄 [AI 에이전트 프롬프트] `models/model.py` 구현 지침
```text
프롬프트:
안드레이 카파시의 nanoGPT를 기반으로 하는 Decoder-only Transformer `models/model.py`를 구현하라.
필수 요구사항:
1. GPTConfig 데이터클래스를 포함하여 n_layer, n_head, n_embd, block_size, vocab_size를 제어할 수 있게 하라.
2. CausalSelfAttention class, MLP class, Block class를 모듈화하여 작성하라.
3. 최종 GPT 클래스에는 forward(idx, targets=None) 메서드가 포함되어야 하며, targets가 주어지면 CrossEntropyLoss를 계산하여 반환해야 한다.
4. 파라미터 수를 카운트하는 메서드(`get_num_params`)를 구현하여 실제 N의 크기를 로깅할 수 있게 하라.
```

#### 📄 [AI 에이전트 프롬프트] `train.py` 구현 지침
```text
프롬프트:
혼합 정밀도(torch.amp)와 그레디언트 누적(Gradient Accumulation) 기능이 내장된 `train.py` 소스코드를 구현하라.
필수 요구사항:
1. `config/` 디렉토리에 정의된 하이퍼파라미터 스크립트를 동적으로 로드할 수 있도록 파서나 설정을 지원하라.
2. 메모리 부족(OOM)을 방지하기 위해 사용자가 지정한 batch_size가 크더라도 `gradient_accumulation_steps`를 통해 하드웨어 제약 조건 내에서 가상 배치를 구현하라.
3. AdamW 옵티마이저와 Cosine Learning Rate Decay 스케줄러를 적용하라.
4. 완습 시점 또는 지정된 주기마다 최저 Validation Loss를 기록하고 `weights/` 디렉토리에 모델 체크포인트를 저장하라.
5. wandb를 연동하여 'train/loss', 'val/loss', 'iter', 'lr' 그리고 누적 학습된 토큰 수(Tokens Seen)를 실시간 로깅하라.
```

---

### 📅 3주차: Scaling Law 수식화 분석 및 Log-Log Plot 도출
- **목표:** 학습된 4개 모델의 최저 Validation Loss를 수집하여 멱함수 법칙(Power-law) 그래프를 그리고 스케일링 지수를 도출한다.

#### 📄 [AI 에이전트 프롬프트] `utils/plot.py` 구현 지침
```text
프롬프트:
matplotlib와 numpy를 이용해 스케일링 법칙을 시각화하는 `utils/plot.py` 코드를 작성하라.
필수 요구사항:
1. 하드코딩 혹은 WandB API를 통해 4개 모델(Tiny, Small, Medium, Large)의 '총 파라미터 수(N)'와 '최종 Validation Loss($L_{val}$)' 데이터를 배열로 입력받는다.
2. X축을 Parameter Size ($N$), Y축을 최소 Validation Loss ($L$)로 설정한다.
3. 양쪽 축 모두에 로그 스케일을 적용한 Log-Log Plot을 생성하라 (`plt.xscale('log')`, `plt.yscale('log')`).
4. 데이터 포인트들에 대해 선형 회귀(Linear Regression / Polyfit)를 수행하여 기울기 $lpha$ (Scaling Exponent)를 계산하고 그래프 내 레이블로 표시하라. ($L(N) pprox A \cdot N^{-lpha}$)
5. 완성된 그래프를 `scaling_law_plot.png`로 저장하라.
```

---

### 📅 4주차: 모델 서빙 및 발현 현상(Emergence) 벤치마킹
- **목표:** 동일한 TextRPG 프롬프트를 입력하여 모델 규모 성장에 따른 생성 텍스트의 품질 변화 및 '문법 지배력의 계단식 도약'을 리포팅한다.

#### 📄 [AI 에이전트 프롬프트] `sample.py` 구현 지침
```text
프롬프트:
체크포인트 저장소에서 모델을 로드하여 텍스트를 자동 생성하는 `sample.py`를 작성하라.
필수 요구사항:
1. 사용자로부터 프롬프트 문자열(예: "[SYSTEM] 던전에 입장했습니다. 당신의 행동은?")을 입력받는다.
2. 학습 시 사용했던 토크나이저를 이용해 인코딩한 뒤, 최상위 K개 토큰을 필터링하는 Top-K Sampling 방식을 구현하라 (Temperature 조절 기능 포함).
3. Tiny부터 Large까지 4개 모델 저장 경로를 순회하며 동일 프롬프트에 대한 생성 결과를 터미널에 비교 출력하여, 모델 스케일 확장에 따른 '문법 및 도메인 지식 발현 현상'을 검증할 수 있도록 포맷팅하라.
```

---

## ⚡ 4. 방구석 환경 맞춤형 리스크 관리 및 AI 대응 로직 (Troubleshooting)

AI 에이전트가 코드를 작성하거나 디버깅할 때 발생할 수 있는 주요 병목 현상과 이에 대한 사전 대응 규칙입니다.

### 1. VRAM 부족 현상 (Out Of Memory 예방 로직)
- **증상:** Large 모델 학습 시 `RuntimeError: CUDA out of memory` 발생.
- **AI 프롬프트 반영 솔루션:** `train.py` 내부에 배치 제어 로직을 컴팩트하게 탑재하도록 명시합니다.
  ```python
  # AI는 내부적으로 이 로직을 활용해 실제 하드웨어 메모리에 맞춰 가상 배치를 돌리도록 코딩해야 함
  effective_batch_size = 32  # 목표 배치 사이즈
  micro_batch_size = 4       # 실제 GPU에 올라가는 배치 사이즈 (VRAM에 맞춰 축소)
  gradient_accumulation_steps = effective_batch_size // micro_batch_size
  ```

### 2. Overfitting (과적합 및 스케일링 왜곡 방지)
- **증상:** 데이터셋 크기가 고정된 상태에서 모델 파라미터($N$)만 키우면, Validation Loss가 떨어지다가 다시 치솟아 깔끔한 직선이 깨짐.
- **AI 프롬프트 반영 솔루션:**
  `data/prepare.py`에서 토큰 데이터를 샘플링할 때 데이터 크기 $D$를 모델 스케일 테이블에 지정된 크기대로 슬라이싱하여 학습 데이터 크기를 의도적으로 조절 제어하는 기능을 스크립트에 탑재하게 유도합니다.

---

## 📌 5. AI 에이전트 실행 명령어 시퀀스 (Execution Sequence)
에이전트가 이 프로젝트를 한 단계씩 완수하기 위해 터미널에서 수행해야 하는 순서입니다.

```bash
# 1. 환경 세팅 및 의존성 다운로드
pip install -r requirements.txt

# 2. 전처리 스크립트 실행 (데이터 준비)
python data/textrpg/prepare.py

# 3. 모델별 학습 자동화 실행 (스케일링 순차 학습)
python train.py --config=config/train_tiny.py
python train.py --config=config/train_small.py
python train.py --config=config/train_medium.py
python train.py --config=config/train_large.py

# 4. 결과 분석 및 Scaling Law 플롯 그리기
python utils/plot.py

# 5. 추론 및 발현 현상 정성 분석
python sample.py --prompt="[SYSTEM] 앞이 보이지 않는 깊은 숲속에 도착했습니다. 무기는 부러진 검뿐입니다. 당신의 다음 행동은?"
```

# 🤖 AI Agent Execution Prompt: Scaling Law Verification Project

이 문서는 AI 에이전트가 "Mini-GPT 기반 텍스트 액션 생성 및 시뮬레이션 (Mini-TextRPG)" 모델의 Scaling Law 검증 프로젝트를 자율적으로 완수할 수 있도록 설계된 마스터 프롬프트이자 상세 계획서입니다. 에이전트는 이 문서에 명시된 순서, 구조, 세부 지침을 엄격하게 따라 프로젝트를 구축하고 실행해야 합니다.

## 🎯 1. 프로젝트 개요 및 에이전트 목표
- **목표:** Andrej Karpathy의 nanoGPT를 개조한 Decoder-Only Transformer 모델을 4가지 스케일(Tiny, Small, Medium, Large)로 구현하고 학습하여, Chinchilla Scaling Law에 따른 성능 향상을 시각화 및 검증한다.
- **에이전트 역할:** 디렉토리 구조 생성, 소스 코드 작성(모델, 전처리, 학습, 추론, 시각화), 하이퍼파라미터 설정, 에러 핸들링 및 전체 파이프라인 테스트 수행.

## 🛠 2. 기술 스택 및 환경 설정 가이드
에이전트는 다음 환경을 가정하고 코드를 작성해야 합니다.
- **언어:** Python 3.10 이상
- **딥러닝 프레임워크:** PyTorch 2.0 이상 (CUDA 11.8+ 또는 Apple Silicon MPS 호환성 고려)
- **로깅 및 시각화:** Weights & Biases (wandb), matplotlib, numpy
- **토크나이저:** Character-level custom tokenizer 또는 tiktoken (gpt2)
- **패키지 관리:** 프로젝트 루트에 필수 패키지를 명시한 `requirements.txt` 생성

## 📂 3. 디렉토리 구조 및 파일 관리 계획
프로젝트 루트 폴더(`scaling-law-textrpg/`)에 다음 구조를 강제하여 폴더와 파일을 생성하십시오. (코드로 실행 시, 존재하지 않는 디렉토리는 `os.makedirs` 등으로 자동 생성되도록 구현할 것)

```text
scaling-law-textrpg/
├── config/
│   ├── train_tiny.py
│   ├── train_small.py
│   ├── train_medium.py
│   └── train_large.py
├── data/
│   └── textrpg/
│       ├── input.txt            # 원본 TextRPG 로그 데이터
│       ├── prepare.py           # 데이터 전처리 및 토큰화 스크립트
│       ├── train.bin            # 토큰화된 학습 데이터 (바이너리)
│       └── val.bin              # 토큰화된 검증 데이터 (바이너리)
├── models/
│   ├── __init__.py
│   └── model.py                 # GPT 아키텍처 구조 정의 (nanoGPT 기반)
├── utils/
│   ├── __init__.py
│   ├── logger.py                # wandb 및 터미널 로깅 유틸리티
│   └── plot.py                  # Log-Log Plot 시각화 스크립트
├── weights/                     # 각 모델별 체크포인트(.pt) 저장 디렉토리
├── train.py                     # 혼합 정밀도(AMP) 및 메인 학습 스크립트
├── sample.py                    # 학습 모델 추론 및 발현 현상(Emergence) 테스트
├── requirements.txt             # 의존성 패키지 목록
└── README.md                    # 프로젝트 가이드
```

## 📊 4. 모델 스케일링 설정 (하이퍼파라미터 테이블)
에이전트는 `config/` 내부의 각 파이썬 파일을 생성할 때 다음 수치를 정확하게 반영해야 합니다. 특히 데이터 크기($D$) 제어를 위해 **학습 데이터 로드 시 제한 로직**을 반드시 구현해야 과적합 방지 및 정확한 Scaling Law를 검증할 수 있습니다.

| 모델 레벨 | 임베딩 ($d_{model}$) | 레이어 ($n_{layer}$) | 헤드 ($n_{head}$) | 컨텍스트 (Block Size) | 총 파라미터($N$) | 목표 데이터양($D$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tiny** | 64 | 2 | 2 | 64 | ~0.1M (10만) | 10,000 토큰 |
| **Small** | 128 | 4 | 4 | 128 | ~0.8M (80만) | 50,000 토큰 |
| **Medium** | 256 | 6 | 8 | 256 | ~4.5M (450만)| 200,000 토큰 |
| **Large** | 512 | 8 | 8 | 512 | ~25M (2500만)| 1,000,000 토큰 |

## 🚀 5. 단계별 구현 상세 프롬프트 (Action Plan)
에이전트는 아래의 Step에 맞춰 코드를 하나씩 작성하고 검증해야 합니다.

### Step 1. 데이터 파이프라인 구축 (`data/textrpg/prepare.py`)
- **Action:** 원본 `input.txt`를 읽고 character-level (또는 tiktoken)로 토큰화한 뒤, Train(90%)과 Val(10%)로 분할 저장하는 스크립트를 작성하라.
- **세부 요구사항:**
  - `encode`와 `decode` 함수 구현.
  - 토큰화된 데이터를 `np.uint16` 형태로 메모리 맵핑하여 `train.bin`과 `val.bin` 파일로 저장.
  - 전처리 완료 시 총 토큰 수와 Vocab Size를 터미널에 출력.

### Step 2. 모델 아키텍처 설계 (`models/model.py`)
- **Action:** nanoGPT 구조의 Decoder-only Transformer를 작성하라.
- **세부 요구사항:**
  - `GPTConfig` 데이터 클래스(`n_layer`, `n_head`, `n_embd`, `block_size`, `vocab_size`) 제공.
  - `CausalSelfAttention`, `MLP`, `Block` 클래스를 모듈화.
  - 최종 `GPT` 클래스의 `forward(idx, targets=None)`에서 `targets`가 들어오면 `CrossEntropyLoss`를 계산하여 반환할 것.
  - 파라미터 수(N)를 계산하여 반환하는 `get_num_params()` 함수 포함.

### Step 3. 학습 파이프라인 구축 (`train.py` & `config/*.py`)
- **Action:** 모델 훈련을 담당하는 메인 스크립트 작성.
- **세부 요구사항:**
  - 파서 또는 설정을 통해 `config/` 디렉토리의 파일 설정을 동적으로 불러오도록 구현.
  - **OOM 대비 가상 배치:** 사용자가 지정한 `batch_size`를 유지하되 실제 VRAM 한계에 맞추어 `gradient_accumulation_steps`를 내부적으로 계산하고 동작하게 할 것. (예: 목표배치 32, 실제 마이크로배치 4 -> accumulation_steps=8)
  - PyTorch AMP(`torch.autocast`) 혼합 정밀도 적용 및 AdamW, Cosine LR Decay 사용.
  - `wandb` 연동: `train/loss`, `val/loss`, `iter`, `lr`, 누적 토큰 수(Tokens Seen)를 실시간 로깅.
  - **과적합 방지 데이터 슬라이싱 로직:** 모델 스케일링 설정에 맞춰 목표 데이터양($D$) 만큼만 데이터를 가져와 학습을 진행하도록 제어 로직 탑재.
  - Validation Loss가 최저치로 갱신될 때마다 모델 가중치를 `weights/`에 저장 (`[model_level]_ckpt.pt`).

### Step 4. 시각화 및 Scaling Law 도출 (`utils/plot.py`)
- **Action:** 4개 모델의 최저 Validation Loss를 이용해 Log-Log Plot을 그리는 스크립트 작성.
- **세부 요구사항:**
  - WandB API를 통해 데이터를 페치하거나 하드코딩된 결과를 배열로 받음.
  - X축: 파라미터 수($N$), Y축: Val Loss($L$). 양축 모두 로그 스케일(`plt.xscale('log')`, `plt.yscale('log')`) 적용.
  - Numpy `polyfit`을 통해 선형 회귀를 수행하여 기울기 $\alpha$ (Scaling Exponent)를 계산하고 그래프 내 레이블로 표시.
  - 결과물을 `scaling_law_plot.png` 이미지 파일로 저장.

### Step 5. 텍스트 추론기 및 정성 평가 (`sample.py`)
- **Action:** 학습된 모델을 로드하여 TextRPG 프롬프트에 대응하는 다음 텍스트를 생성하는 코드 작성.
- **세부 요구사항:**
  - `weights/`의 Tiny ~ Large 체크포인트 4개를 모두 순회 로드.
  - Top-K Sampling 로직 및 Temperature 제어 기능 구현.
  - 동일한 프롬프트 문자열(예: `[SYSTEM] 던전에 입장했습니다.`)을 입력하면 4개 모델의 생성 결과를 비교 출력하여 모델 스케일 확장에 따른 문법 지배력의 향상을 관찰할 수 있도록 포맷팅.

## ⚠️ 6. 트러블슈팅 및 리스크 관리 규칙 (Troubleshooting)
에이전트는 코드 작성 또는 버그 픽스 시 아래 규칙을 반드시 준수하십시오.
1. **VRAM OOM (Out Of Memory) 발생 시:**
   - 즉시 `train.py`의 `micro_batch_size`를 절반으로 줄이고, 그만큼 `gradient_accumulation_steps`를 늘려 VRAM 점유율을 제어하도록 코드를 수정하라.
2. **Loss가 다시 치솟는 과적합(Overfitting) 발생 시:**
   - 파라미터($N$) 대비 학습 데이터($D$)가 너무 많거나 적어서 발생한다. 스케일링 테이블에 명시된 데이터 양까지만 데이터를 잘라(Slicing) 학습 루프에 공급하도록 데이터 로더를 수정하라.
3. **패키지 충돌 / 모듈 임포트 에러 발생 시:**
   - `PYTHONPATH` 설정이 필요한지 확인하거나 `__init__.py` 파일들이 올바른 위치에 있는지 재검토하라.

## 🏃‍♂️ 7. 터미널 실행 시퀀스 (Execution Sequence)
에이전트는 프로젝트 구축 후 터미널에서 아래의 명령어 시퀀스를 순차적으로 실행하여 전체 파이프라인의 정상 동작을 검증해야 합니다.

```bash
# 1. 환경 세팅 및 의존성 다운로드
pip install -r requirements.txt

# 2. 기초 디렉토리 구조 생성
mkdir -p data/textrpg config models utils weights

# 3. 데이터 전처리
python data/textrpg/prepare.py

# 4. 스케일링별 순차 학습
python train.py --config config/train_tiny.py
python train.py --config config/train_small.py
python train.py --config config/train_medium.py
python train.py --config config/train_large.py

# 5. 시각화 플롯 도출
python utils/plot.py

# 6. 발현 현상(Emergence) 벤치마킹 및 추론
python sample.py --prompt "[SYSTEM] 깊은 숲속에 도달했습니다. 무기는 부러진 검뿐입니다. 당신의 다음 행동은?"
```

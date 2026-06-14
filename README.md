# Dialogue Summarization NLP-4 (Team Repository)

> 한국어 일상 대화 요약 NLP 경진대회 (FastCampus AI 부트캠프 24기) **4조** 의 Public LB 1위 (54.6766) 달성 코드입니다.

## 🏆 결과 요약

| 평가 | 점수 | 순위 |
|---|---|---|
| **Public LB** | **54.6766** | **★ 1위** (NLP 6팀 중) |
| Private LB | 52.4498 | ◇ 2위 |

---

## 📂 레포 구조

```
dialogue-summarization-nlp-4/             # 레포 루트 (본 README 위치)
├── code/                                 # Public LB 1위 만든 핵심 코드
│   ├── src/
│   │   ├── eda.py                        # 탐색적 데이터 분석
│   │   ├── preprocessing.py              # 전처리 (화자 태그 정규화)
│   │   ├── dataset.py                    # Dataset 클래스 (Qwen 추론용)
│   │   ├── metrics.py                    # ROUGE F1 (Mecab 평가)
│   │   ├── qwen3_14b_response_only.py    # ★ Qwen3-14B SFT 학습 (LB 51.85)
│   │   └── qwen3_14b_inference.py        # ★ Beam=4 lp=0.6 추론 (LB 54.6766)
│   ├── configs/
│   │   └── config_qwen3_14b.yaml         # Qwen3-14B 학습 설정
│   ├── scripts/
│   │   └── setup_qwen_env.sh             # qwen_env 환경 구축
│   ├── requirements_server_qwen_env.txt         # Qwen 학습/추론 의존성
│   └── requirements_server_py310.txt            # ROUGE 평가 의존성
└── docs/
    └── _패스트캠퍼스__AI_부트캠프_24기_NLP_경진대회_발표자료_4조_Final.pptx
```

---

## 🚀 Public LB 1위 재현 (3단계)

### Step 1. 환경 구성

```bash
# 환경: 시스템 Python (가상환경 진입 전)
# 위치: 레포 루트

cd code/scripts/
bash setup_qwen_env.sh
source ~/qwen_env/bin/activate
pip install -r ../requirements_server_qwen_env.txt
```

### Step 2. Qwen3-14B SFT 학습 (약 9시간)

```bash
# 환경: qwen_env 활성화됨
# 위치: code/src/

cd ../src/

# 메모리 환경변수 (한 번만)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 백그라운드 학습 (SSH 끊김 안전 패턴)
mkdir -p ../logs
nohup python qwen3_14b_response_only.py \
    > ../logs/qwen3_sft_$(date +%Y%m%d_%H%M%S).log 2>&1 &
disown
echo "PID: $!"
```

학습 완료 후 체크포인트: `./output_qwen3_14b_response_only/lora_adapter/`

### Step 3. Beam=4 lp=0.6 추론 (LB 54.6766)

```bash
# 환경: qwen_env
# 위치: code/src/

python qwen3_14b_inference.py \
    --mode test \
    --ckpt ./output_qwen3_14b_response_only/lora_adapter \
    --num_beams 4 \
    --length_penalty 0.6 \
    --out ../prediction/submission_qwen_beam4_lp06.csv
```

생성된 `submission_qwen_beam4_lp06.csv`를 대회 사이트에 제출 → **LB 54.6766**

---

## 🎯 핵심 모델 정보

| 항목 | 값 |
|---|---|
| 베이스 모델 | `unsloth/Qwen3-14B` (FP16 ~28GB) |
| 양자화 | **Unsloth + BnB 4-bit (NF4)** → ~7GB 압축 |
| 학습 방식 | LoRA r=32, α=64, dropout=0.05 |
| 마스킹 | Response-Only (assistant 응답만 학습) |
| 최적화 | AdamW, lr=2e-4, batch=1, grad_acc=4 |
| Epochs | 3 (best ckpt epoch 2) |
| 학습 시간 | 약 9시간 24분 (RTX 3090) |
| **디코딩** | **Beam Search num_beams=4, length_penalty=0.6** ★ |

---

## ⚙️ W&B 통합 (선택)

학습 스크립트는 `WANDB_REPORT_TO` 환경변수로 토글 가능합니다.

```bash
# 비활성 (기본)
python qwen3_14b_response_only.py

# 활성화
export WANDB_REPORT_TO=wandb
export WANDB_PROJECT=dialogue-summarization
export WANDB_NAME=qwen-sft-day14
python qwen3_14b_response_only.py
```

---

## 🔄 Git 작업

이 레포는 다음 SSH 주소에서 관리됩니다:

```bash
git@github.com:AIBootcamp24th/dialogue-summarization-nlp-4.git
```

```bash
# 클론
git clone git@github.com:AIBootcamp24th/dialogue-summarization-nlp-4.git
cd dialogue-summarization-nlp-4

# 코드 작업 위치
cd code/src/
```

---

## 📊 핵심 데이터 정보

| 항목 | 값 |
|---|---|
| Train | 12,457 samples |
| Dev | 499 samples |
| Test | 499 samples |
| 입력 | 한국어 일상 대화 (avg 9.5턴, 406자) |
| 출력 | 1~3문장 요약 (avg 86자) |
| 평가식 | `(R-1 + R-2 + R-L) / 3 × 100` (Mecab tokenizer) |

---

## 📚 발표 자료

`docs/` 폴더의 PPTX 파일은 12 페이지 학술 톤 발표 자료입니다 (대회 발표회용).

주요 내용:
- 대회 결과 및 회고 (Public 1위 → Private 2위)
- 데이터 특징 & 평가 지표
- 최종 제출 모델 구조 (Qwen3-14B + LoRA SFT + Beam Search)
- 6팀 리더보드 결과 비교
- Public-Private 순위 역전 분석
- 학술적 인사이트 5가지

---

## ⚙️ 환경 안내

**필수 (Public LB 1위 재현):**
- `qwen_env` (서버, GPU 필수): Qwen3-14B 학습 + Beam Search 추론

**선택 (자체 평가/EDA):**
- `py310` (서버): 자체 ROUGE 평가 (`metrics.py`), EDA (`eda.py`)

---

## 📝 라이선스

본 코드는 FastCampus AI 부트캠프 24기 NLP 경진대회 4조의 발표 자료입니다.

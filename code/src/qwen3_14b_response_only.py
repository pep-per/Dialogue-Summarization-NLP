"""
Qwen3-14B Response-Only SFT (멘토 노트북 정확한 레시피, v24)

환경: qwen_env (unsloth==2026.4.4 stable pair)
멘토 검증치: dev Mecab ROUGE-1 = 0.5641 (단일 모델 best)
학습 시간: RTX 3090 + 3 epoch ≈ 9h (실측, 28초/step × 1170 step)

핵심 차별점 (Baseline SFT 대비 +0.24 ROUGE):
- Response-Only Loss: ResponseOnlyDataCollator로 system+user 토큰 마스킹
- assistant 응답 토큰만 학습 → 모델이 "프롬프트 외우기"가 아니라 "요약 생성"에 집중

주의:
- 반드시 qwen_env에서 실행 (py310 환경 아님!)
- 학습 데이터: train.csv (multi-ref 사용 안 함, 멘토 노트북과 동일)
- 학습 후 ckpt: ./output_qwen3_14b_response_only/lora_adapter/
"""
import warnings; warnings.filterwarnings('ignore')
import os
import re
import random
from dataclasses import dataclass
from typing import Any, Dict, List

import pandas as pd
import numpy as np
import torch
from datasets import Dataset

from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer, SFTConfig

# unified: wandb 토글 (기본 'none', 환경변수 WANDB_REPORT_TO=wandb 시 활성)
REPORT_TO = os.environ.get('WANDB_REPORT_TO', 'none')
if REPORT_TO == 'wandb':
    import wandb
    wandb.init(
        project=os.environ.get('WANDB_PROJECT', 'dialogue-summarization'),
        name=os.environ.get('WANDB_NAME', 'qwen3-14b-response-only'),
        entity=os.environ.get('WANDB_ENTITY', None),
    )

# 재현성
random.seed(3407)
np.random.seed(3407)
torch.manual_seed(3407)


# ============================================================
# 하이퍼파라미터 (멘토 노트북 정확히 복제)
# ============================================================
MODEL_NAME = "unsloth/Qwen3-14B"
MAX_SEQ_LENGTH = 2048

# LoRA (멘토 best)
LORA_R = 32
LORA_ALPHA = 32
LORA_DROPOUT = 0.0

# Training
LEARNING_RATE = 2e-4
EPOCHS = 3
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01

# Batch (RTX 3090 24GB)
PER_DEVICE_BATCH = 1
GRAD_ACCUM = 32

OUTPUT_DIR = "./output_qwen3_14b_response_only"


# ============================================================
# 1. 모델 + LoRA 로드
# ============================================================
print("=" * 60)
print("Qwen3-14B Response-Only SFT (mentor recipe)")
print("=" * 60)

print(f"\nLoading {MODEL_NAME} (4bit nf4)...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
    full_finetuning=False,
)
print(f"✅ Model loaded")

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
    use_rslora=False,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",   # Attention
        "gate_proj", "up_proj", "down_proj",       # FFN
    ],
)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"✅ LoRA: trainable {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")


# ============================================================
# 2. 프롬프트 (멘토 노트북 정확히 복제)
# ============================================================
SYSTEM_PROMPT = (
    "당신은 한국어 대화 요약 전문가입니다. "
    "대화에는 #Person1#, #Person2# 등의 화자 태그가 사용됩니다. "
    "요약할 때 이 화자 태그를 그대로 사용하여 누가 무엇을 했는지 명확히 구분해주세요. "
    "핵심 내용만 1~3문장으로 간결하게 요약하세요."
)

USER_TEMPLATE = (
    "아래 대화를 읽고 핵심 내용을 요약해주세요. "
    "화자 태그(#Person1# 등)를 유지하세요.\n\n{dialogue}"
)


def create_messages(dialogue, summary=None, is_train=True):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(dialogue=dialogue)},
    ]
    if is_train and summary is not None:
        messages.append({"role": "assistant", "content": str(summary)})
    return messages


# ============================================================
# 3. Response-Only DataCollator (★ 결정적 차이 +0.24 ROUGE)
# ============================================================
@dataclass
class ResponseOnlyDataCollator:
    """프롬프트 토큰을 -100으로 마스킹하여 응답(요약)만 학습.

    PyTorch의 CrossEntropyLoss는 label이 -100인 토큰을 무시합니다.
    이를 이용해 system + user 프롬프트 부분의 label을 -100으로 설정하면,
    모델 응답(요약) 부분에 대해서만 loss가 계산됩니다.

    멘토 검증: 전체 시퀀스 학습 ~0.32 → Response-Only 0.5641 (Mecab dev R-1)
    """
    tokenizer: Any
    response_template_ids: List[int] = None
    max_length: int = 2048

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        if "input_ids" in features[0]:
            batch = self.tokenizer.pad(
                features, padding=True,
                max_length=self.max_length, return_tensors="pt"
            )
        else:
            texts = [f["text"] for f in features]
            batch = self.tokenizer(
                texts, return_tensors="pt", padding=True,
                truncation=True, max_length=self.max_length
            )

        labels = batch["input_ids"].clone()

        for i in range(len(labels)):
            ids = batch["input_ids"][i].tolist()
            response_start = self._find_response_start(ids)
            if response_start >= 0:
                labels[i, :response_start] = -100   # 프롬프트 마스킹
            labels[i, batch["attention_mask"][i] == 0] = -100   # 패딩 마스킹

        batch["labels"] = labels
        return batch

    def _find_response_start(self, ids: List[int]) -> int:
        """assistant 응답 시작 위치 검색."""
        template = self.response_template_ids
        if template is None:
            return 0
        last_pos = -1
        for i in range(len(ids) - len(template) + 1):
            if ids[i:i + len(template)] == template:
                last_pos = i + len(template)
        return last_pos


# Response template (Qwen3 chat 형식)
response_template_str = "<|im_start|>assistant\n"
response_template_ids = tokenizer.encode(response_template_str, add_special_tokens=False)
print(f"\nResponse template IDs: {response_template_ids}")

collator = ResponseOnlyDataCollator(
    tokenizer=tokenizer,
    response_template_ids=response_template_ids,
    max_length=MAX_SEQ_LENGTH,
)


# ============================================================
# 4. 데이터셋 (train.csv 그대로 사용 — 멘토 노트북과 동일)
# ============================================================
DATA_PATH = "../../data"
train_df = pd.read_csv(f"{DATA_PATH}/train.csv")
dev_df = pd.read_csv(f"{DATA_PATH}/dev.csv")
print(f"\n✅ Train: {len(train_df)}, Dev: {len(dev_df)}")


def formatting_prompts_func(examples):
    texts = []
    for d, s in zip(examples["dialogue"], examples["summary"]):
        msgs = create_messages(d, s, is_train=True)
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        texts.append(text)
    return {"text": texts}


train_dataset = Dataset.from_pandas(train_df[["dialogue", "summary"]]).map(
    formatting_prompts_func, batched=True
)
dev_dataset = Dataset.from_pandas(dev_df[["dialogue", "summary"]]).map(
    formatting_prompts_func, batched=True
)

print(f"\n=== Sample (first 500 chars) ===")
print(train_dataset[0]["text"][:500])


# ============================================================
# 5. SFTTrainer
# ============================================================
sft_config = SFTConfig(
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    packing=False,

    per_device_train_batch_size=PER_DEVICE_BATCH,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_ratio=WARMUP_RATIO,
    weight_decay=WEIGHT_DECAY,

    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),

    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",

    seed=3407,
    output_dir=OUTPUT_DIR,
    logging_dir="../logs",                # unified: logs는 code/logs/에 저장
    report_to=REPORT_TO,                  # unified: wandb 토글
    optim="adamw_8bit",
    max_grad_norm=1.0,
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=dev_dataset,
    args=sft_config,
    data_collator=collator,    # ★ Response-only Loss
)

print("\n" + "=" * 60)
print("Training started (Response-Only Loss)")
print("=" * 60)
print(f"  Effective batch: {PER_DEVICE_BATCH * GRAD_ACCUM}")
print(f"  Total steps: ~{len(train_dataset) // (PER_DEVICE_BATCH * GRAD_ACCUM) * EPOCHS}")
print(f"  Estimated time: ~9h on RTX 3090 (실측: 28초/step)")
print()

trainer_stats = trainer.train()
print(f"\n학습 완료!")
print(f"  총 학습 시간: {trainer_stats.metrics['train_runtime']:.0f}초")
print(f"  최종 train loss: {trainer_stats.metrics['train_loss']:.4f}")


# ============================================================
# 6. LoRA 어댑터 저장
# ============================================================
LORA_PATH = os.path.join(OUTPUT_DIR, "lora_adapter")
model.save_pretrained(LORA_PATH)
tokenizer.save_pretrained(LORA_PATH)
print(f"\n✅ LoRA saved: {LORA_PATH}")

# unified: wandb 정리
if REPORT_TO == "wandb":
    wandb.finish()

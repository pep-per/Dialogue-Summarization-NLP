"""
Qwen3-14B Response-Only SFT 추론 (멘토 레시피, v24)

환경: qwen_env

사용법:
  # dev 평가 (Mecab ROUGE)
  python qwen3_14b_inference.py --mode dev --ckpt ./output_qwen3_14b_response_only/lora_adapter

  # test 단일 추론 + 제출 파일 생성
  python qwen3_14b_inference.py --mode test --prompt dev_save \
      --ckpt ./output_qwen3_14b_response_only/lora_adapter \
      --out ./prediction_qwen3_14b/submission_dev_save.csv

  # length_penalty 변형
  python qwen3_14b_inference.py --mode test --prompt dev_save \
      --ckpt ... --length_penalty 1.2 --out ...
"""
import warnings; warnings.filterwarnings('ignore')
import argparse
import os
import re

import pandas as pd
import torch
from tqdm import tqdm

from unsloth import FastLanguageModel
from peft import PeftModel


# ============================================================
# 8개 프롬프트 변형 (멘토 노트북 정확히 복제)
# ============================================================
PROMPTS = {
    "dev_save": {
        "system": (
            "당신은 한국어 대화 요약 전문가입니다. "
            "대화에는 #Person1#, #Person2# 등의 화자 태그가 사용됩니다. "
            "요약할 때 이 화자 태그를 그대로 사용하여 누가 무엇을 했는지 명확히 구분해주세요. "
            "핵심 내용만 1~3문장으로 간결하게 요약하세요."
        ),
        "user": "아래 대화를 읽고 핵심 내용을 요약해주세요. 화자 태그(#Person1# 등)를 유지하세요.\n\n{dialogue}",
    },
    "abstract": {
        "system": (
            "당신은 한국어 대화 요약 전문가입니다. "
            "대화의 주요 주제와 화자들의 행동을 요약하세요. "
            "#Person1#, #Person2# 등 화자 태그를 반드시 사용하고, "
            "'~에 대해 이야기한다', '~을 요청한다' 같은 표현을 활용하세요. "
            "1~2문장으로 간결하게 요약하세요."
        ),
        "user": "다음 대화를 요약하세요.\n\n{dialogue}",
    },
    "goldstyle": {
        "system": (
            "당신은 한국어 대화 요약 전문가입니다. "
            "주어진 대화를 읽고 핵심 내용을 1~2문장으로 요약하세요.\n"
            "규칙:\n"
            "- 화자 태그(#Person1#, #Person2# 등)를 반드시 그대로 사용하세요.\n"
            "- 불필요한 세부사항은 생략하고 핵심 행동/결정/결과만 포함하세요.\n"
            "- 요약은 반드시 완전한 문장으로 끝나야 합니다.\n\n"
            "[예시]\n"
            "대화:\n"
            "#Person1#: 이것은 좋은 기본 컴퓨터 패키지입니다.\n"
            "#Person2#: 모뎀도 포함되어 있나요?\n"
            "#Person1#: 네, 내장 모뎀이 있습니다.\n"
            "#Person2#: 좋습니다. 구매하겠습니다.\n\n"
            "요약: #Person1#은 기본 컴퓨터 패키지를 #Person2#에게 보여주고, #Person2#는 구매하기로 한다."
        ),
        "user": "다음 대화를 요약하세요.\n\n{dialogue}",
    },
    "goldstyle_v2": {
        "system": (
            "당신은 한국어 대화 요약 전문가입니다. "
            "대화의 핵심 주제와 화자들의 행동을 추상적으로 요약하세요.\n"
            "규칙:\n"
            "- #Person1#, #Person2# 등 화자 태그를 반드시 사용하세요.\n"
            "- 구체적인 세부사항이나 숫자 대신, 전체적인 주제와 행동을 설명하세요.\n"
            "- '~에 대해 이야기한다', '~을 제안한다', '~을 요청한다' 같은 추상적 표현을 사용하세요.\n"
            "- 1~2문장으로 요약하세요.\n\n"
            "[예시 1]\n"
            "대화: #Person1#: 이 신발 어때? / #Person2#: 좋아 보여. 사자.\n"
            "요약: #Person1#과 #Person2#는 신발에 대해 이야기하고, #Person2#는 구매를 제안한다.\n\n"
            "[예시 2]\n"
            "대화: #Person1#: 어제 그 영화 봤어? / #Person2#: 응, 정말 재밌었어.\n"
            "요약: #Person1#과 #Person2#는 영화에 대해 이야기한다.\n\n"
            "[예시 3]\n"
            "대화: #Person1#: 내일 회의 준비해주세요. / #Person2#: 네, 자료 준비하겠습니다.\n"
            "요약: #Person1#은 #Person2#에게 회의 준비를 요청하고, #Person2#는 동의한다."
        ),
        "user": "다음 대화를 요약하세요.\n\n{dialogue}\n\n요약:",
    },
}


# ============================================================
# 모델 로드
# ============================================================
def load_model(ckpt_path, max_seq_length=2048):
    """Qwen3-14B + LoRA adapter 로드 (추론 모드)."""
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen3-14B",
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )
    model = PeftModel.from_pretrained(model, ckpt_path, is_trainable=False)
    FastLanguageModel.for_inference(model)
    return model, tokenizer


# ============================================================
# 후처리 (멘토 노트북 검증)
# ============================================================
def postprocess(text):
    text = re.sub(r"<\|.*?\|>", "", text)                          # special token
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)  # CoT 잔여물
    text = re.sub(r"<[^>]+>", "", text)                            # HTML 태그
    text = re.sub(r"#\s*Person\s*(\d+)\s*#", r"#Person\1#", text)  # 화자 태그 정규화
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^요약\s*:\s*", "", text).strip()
    return text if text else "빈 요약"


# ============================================================
# Generate
# ============================================================
def generate_summary(model, tokenizer, dialogue, prompt_cfg,
                    max_new_tokens=192, length_penalty=1.0):
    messages = [
        {"role": "system", "content": prompt_cfg["system"]},
        {"role": "user", "content": prompt_cfg["user"].format(dialogue=dialogue)},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=2048).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,                    # greedy (재현성)
            length_penalty=length_penalty,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    summary = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return postprocess(summary)


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["dev", "test"])
    parser.add_argument("--ckpt", required=True, help="LoRA adapter path")
    parser.add_argument("--prompt", default="dev_save",
                        choices=list(PROMPTS.keys()))
    parser.add_argument("--out", default=None, help="Output CSV path")
    parser.add_argument("--length_penalty", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--data_path", default="../../data")
    args = parser.parse_args()

    print(f"=== Qwen3-14B Inference ===")
    print(f"  Mode: {args.mode}")
    print(f"  Ckpt: {args.ckpt}")
    print(f"  Prompt: {args.prompt}")
    print(f"  Length penalty: {args.length_penalty}")

    # 모델 로드
    model, tokenizer = load_model(args.ckpt)

    # 데이터
    if args.mode == "dev":
        df = pd.read_csv(f"{args.data_path}/dev.csv")
    else:
        df = pd.read_csv(f"{args.data_path}/test.csv")
    print(f"  Data: {len(df)} rows")

    # 추론
    prompt_cfg = PROMPTS[args.prompt]
    preds = []
    for i in tqdm(range(len(df)), desc=f"Inference ({args.prompt})"):
        pred = generate_summary(
            model, tokenizer, df.iloc[i]["dialogue"], prompt_cfg,
            max_new_tokens=args.max_new_tokens,
            length_penalty=args.length_penalty,
        )
        preds.append(pred)

    # 저장
    if args.out is None:
        if args.mode == "dev":
            args.out = f"./prediction_qwen3_14b/dev_predictions_{args.prompt}.csv"
        else:
            args.out = f"./prediction_qwen3_14b/submission_{args.prompt}.csv"

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # 제출 형식: sample_submission.csv 호환 (Unnamed: 0 인덱스 컬럼 포함)
    out_df = pd.DataFrame({"fname": df["fname"], "summary": preds})
    out_df.to_csv(args.out, index=True)
    print(f"\n✅ Saved: {args.out} ({len(out_df)} rows)")

    # dev mode: Mecab ROUGE 계산
    if args.mode == "dev":
        try:
            from metrics import compute_rouge_morph
            golds = df["summary"].astype(str).tolist()
            scores = compute_rouge_morph(preds, golds)
            print(f"\n=== Dev Mecab ROUGE ===")
            print(f"  ROUGE-1: {scores['rouge1']:.4f}")
            print(f"  ROUGE-2: {scores['rouge2']:.4f}")
            print(f"  ROUGE-L: {scores['rougeL']:.4f}")
            print(f"  Avg:     {scores['rouge_avg']:.4f}")
            print(f"\n  Mentor target: 0.5641 (R-1)")
        except ImportError:
            print("⚠️ metrics.py 미발견 — ROUGE 계산 건너뛰기")


if __name__ == "__main__":
    main()

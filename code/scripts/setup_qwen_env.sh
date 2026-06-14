#!/usr/bin/env bash
# qwen_env 셋업 스크립트 (v24, 멘토 검증된 stable pair 사용)
#
# 사용법:
#   bash scripts/setup_qwen_env.sh
#
# 결과: /data/ephemeral/home/qwen_env (또는 $QWEN_ENV_DIR) venv 생성
# 검증된 스택:
#   - torch==2.10.0+cu128
#   - torchvision==0.25.0+cu128
#   - transformers==5.5.0
#   - peft==0.19.1, accelerate==1.13.0, trl==0.24.0
#   - unsloth==2026.4.4, unsloth_zoo==2026.4.4 (stable pair)
#   - bitsandbytes (auto)

set -e

QWEN_ENV_DIR="${QWEN_ENV_DIR:-/data/ephemeral/home/qwen_env}"

echo "======================================================"
echo "Qwen3-14B 학습용 venv 셋업"
echo "위치: $QWEN_ENV_DIR"
echo "======================================================"

if [ -d "$QWEN_ENV_DIR" ]; then
    echo "⚠️  이미 존재함: $QWEN_ENV_DIR"
    read -p "삭제 후 재생성? [y/N] " confirm
    if [ "$confirm" = "y" ]; then
        rm -rf "$QWEN_ENV_DIR"
    else
        echo "기존 환경 유지. 종료."
        exit 0
    fi
fi

# venv 생성 (현재 python 사용)
python -m venv "$QWEN_ENV_DIR"
source "$QWEN_ENV_DIR/bin/activate"

echo ""
echo "✅ venv 생성: $(which python)"
python --version

# pip 업그레이드
pip install --upgrade pip wheel

# unsloth + zoo stable pair (가장 먼저 — 자동 의존성 해결)
echo ""
echo "=== unsloth stable pair (== 2026.4.4) ==="
pip install --no-cache-dir "unsloth==2026.4.4" "unsloth_zoo==2026.4.4"

# torch + torchvision (cu128, unsloth 권장)
echo ""
echo "=== torch 2.10 + torchvision 0.25 (cu128) ==="
pip install --no-cache-dir \
    "torch==2.10.0" "torchvision==0.25.0" \
    --index-url https://download.pytorch.org/whl/cu128

# 추가 의존성
echo ""
echo "=== 추가 의존성 ==="
pip install bitsandbytes datasets sentencepiece protobuf

# 검증
echo ""
echo "======================================================"
echo "환경 검증"
echo "======================================================"
python << 'PYEOF'
import warnings; warnings.filterwarnings('ignore')

import torch, torchvision
print(f"torch:       {torch.__version__}")
print(f"torchvision: {torchvision.__version__}")
print(f"CUDA:        {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU:         {torch.cuda.get_device_name(0)}")

import transformers, peft, accelerate, trl
print(f"transformers: {transformers.__version__}")
print(f"peft:         {peft.__version__}")
print(f"accelerate:   {accelerate.__version__}")
print(f"trl:          {trl.__version__}")

from unsloth import FastLanguageModel
print(f"\n✅ unsloth FastLanguageModel OK")

import bitsandbytes
print(f"✅ bitsandbytes OK")

import datasets
print(f"✅ datasets {datasets.__version__}")
PYEOF

echo ""
echo "======================================================"
echo "✅ qwen_env 셋업 완료"
echo "======================================================"
echo ""
echo "사용:"
echo "  source $QWEN_ENV_DIR/bin/activate"
echo "  cd <프로젝트>/code_v2/src"
echo "  python qwen3_14b_response_only.py"
echo ""
echo "비활성화:"
echo "  deactivate"

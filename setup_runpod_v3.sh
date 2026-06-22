#!/bin/bash
# ─────────────────────────────────────────────────────────────
# RunPod Quick Setup — CS231N v3 (CLIP backbone)
# Usage: bash setup_runpod_v3.sh
# ─────────────────────────────────────────────────────────────

set -e

echo "================================================"
echo "  CS231N v3 — RunPod Environment Setup"
echo "================================================"

WORK_DIR="/workspace/cs231n"
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

# Ensure HF cache goes to persistent volume
export HF_HOME=/workspace/.cache/huggingface
mkdir -p $HF_HOME

echo ""
echo "1. Checking GPU..."
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

echo "2. Checking PyTorch + CUDA..."
python3 -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  CUDA version: {torch.version.cuda}')
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    print(f'  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"
echo ""

echo "3. Installing dependencies..."
pip install -q --upgrade transformers datasets timm scikit-learn tqdm matplotlib
echo "  Done."
echo ""

echo "4. Pre-downloading models & dataset..."
python3 -c "
import os
os.environ['HF_HOME'] = '/workspace/.cache/huggingface'

from transformers import AutoTokenizer, AutoModel, CLIPModel, CLIPProcessor, CLIPTokenizerFast
from datasets import load_dataset

print('  Downloading CLIP ViT-L/14 (this is ~1.7GB, may take a minute)...')
CLIPModel.from_pretrained('openai/clip-vit-large-patch14')
CLIPProcessor.from_pretrained('openai/clip-vit-large-patch14')
CLIPTokenizerFast.from_pretrained('openai/clip-vit-large-patch14')

print('  Downloading DistilBERT...')
AutoTokenizer.from_pretrained('distilbert-base-uncased')
AutoModel.from_pretrained('distilbert-base-uncased')

print('  Downloading New Yorker Caption Contest dataset...')
ds = load_dataset('jmhessel/newyorker_caption_contest', 'matching')
print(f'  Dataset: train={len(ds[\"train\"])}, val={len(ds[\"validation\"])}, test={len(ds[\"test\"])}')

print('  All downloads complete.')
"
echo ""

echo "5. Disk usage check..."
echo "  Volume (/workspace):"
df -h /workspace | tail -1
echo "  Container:"
df -h / | tail -1
echo ""

echo "================================================"
echo "  Setup complete!"
echo "  Run: cd $WORK_DIR && python3 cs231n_v3.py"
echo "================================================"

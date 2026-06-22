#!/bin/bash
# ─────────────────────────────────────────────────────────────
# RunPod Quick Setup — CS231N Cross-Attention Project
# Run this once after connecting to your pod for the first time.
# Usage: bash setup_runpod.sh
# ─────────────────────────────────────────────────────────────

set -e  # Exit on any error

echo "================================================"
echo "  CS231N Project — RunPod Environment Setup"
echo "================================================"

# Use /workspace as persistent storage (survives pod restarts)
WORK_DIR="/workspace/cs231n"
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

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
    print(f'  VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
"
echo ""

echo "3. Installing dependencies..."
pip install -q --upgrade transformers datasets timm scikit-learn tqdm matplotlib
echo "  Done."
echo ""

echo "4. Verifying imports..."
python3 -c "
import transformers, datasets, timm, sklearn, tqdm
print(f'  transformers: {transformers.__version__}')
print(f'  datasets: {datasets.__version__}')
print(f'  timm: {timm.__version__}')
print('  All imports OK.')
"
echo ""

echo "5. Pre-downloading models & dataset (one-time)..."
python3 -c "
from transformers import AutoTokenizer, AutoModel
import timm
from datasets import load_dataset

print('  Downloading DistilBERT...')
AutoTokenizer.from_pretrained('distilbert-base-uncased')
AutoModel.from_pretrained('distilbert-base-uncased')

print('  Downloading ViT-B/16...')
timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0)

print('  Downloading New Yorker Caption Contest dataset...')
ds = load_dataset('jmhessel/newyorker_caption_contest', 'matching')
print(f'  Dataset: train={len(ds[\"train\"])}, val={len(ds[\"validation\"])}, test={len(ds[\"test\"])}')

print('  All downloads complete.')
"
echo ""

echo "================================================"
echo "  Setup complete!"
echo "  Working directory: $WORK_DIR"
echo ""
echo "  Next steps:"
echo "    1. Copy cs231n_v2.py to $WORK_DIR"
echo "    2. Run: cd $WORK_DIR && python3 cs231n_v2.py"
echo "================================================"

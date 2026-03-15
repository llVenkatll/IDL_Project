#!/bin/bash
# Training script for A100 GPU cluster
# Usage: ./scripts/train_gpu.sh

set -e

echo "=============================================="
echo "DDPM MRI Training on A100 GPU"
echo "=============================================="

# Activate conda/virtualenv if needed (uncomment and modify as needed)
# source ~/miniconda3/bin/activate ddpm
# source ~/venv/bin/activate

# Install requirements if not already installed
if ! python -c "import torch" 2>/dev/null; then
    echo "Installing requirements..."
    pip install -r requirements.txt
fi

# Print environment info
echo ""
echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo ""

# Set environment variables for optimal performance
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDA_ARCH_LIST="8.0"  # A100 compute capability

# Default training parameters optimized for A100 40GB
BATCH_SIZE=${BATCH_SIZE:-32}
GRAD_ACCUM=${GRAD_ACCUM:-2}
EPOCHS=${EPOCHS:-500}
LR=${LR:-2e-4}
BASE_CHANNELS=${BASE_CHANNELS:-64}
IMAGE_SIZE=${IMAGE_SIZE:-256}

# Data paths (modify as needed)
DATA_PATH=${DATA_PATH:-"processed_data/mri_dataset.npy"}
MAT_DIR=${MAT_DIR:-"SIAT_MRIdata200-master/SIAT_MRIdata200"}

echo "Training Configuration:"
echo "  Batch size: $BATCH_SIZE"
echo "  Gradient accumulation: $GRAD_ACCUM"
echo "  Effective batch size: $((BATCH_SIZE * GRAD_ACCUM))"
echo "  Epochs: $EPOCHS"
echo "  Learning rate: $LR"
echo "  Base channels: $BASE_CHANNELS"
echo "  Image size: $IMAGE_SIZE"
echo ""

# Run training
python scripts/train.py \
    --batch-size $BATCH_SIZE \
    --grad-accum $GRAD_ACCUM \
    --epochs $EPOCHS \
    --lr $LR \
    --base-channels $BASE_CHANNELS \
    --image-size $IMAGE_SIZE \
    --data-path "$DATA_PATH" \
    --mat-dir "$MAT_DIR" \
    --use-dual-domain \
    --device cuda \
    --num-workers 8 \
    "$@"

echo ""
echo "Training complete!"

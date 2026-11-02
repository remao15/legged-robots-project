#!/bin/bash
set -e

source "$HOME/.bash_functions/03_jnb.sh"
source "$HOME/.bash_functions/10_venvs.sh"
source "$HOME/.bash_functions/11_kernels.sh"

ENV_NAME="lr-project"
KERNEL_DISPLAY="LR Project Kernel"

echo "=== 1. Cleaning up old environment if it exists ==/="
my_kernels_remove "$ENV_NAME" || true
my_venvs_remove "$ENV_NAME" || true

echo "=== 2. Creating and activating new environment ==/="
my_venvs_create "$ENV_NAME"
my_venvs_activate "$ENV_NAME"

echo "=== 3. Seeding CUDA 12 PyTorch binaries matching gnoto V100 stack ==/="
pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128

echo "=== 4. Seeding compatible CUDA 12 Warp wheel for Volta GPUs ==/="
pip install https://github.com/NVIDIA/warp/releases/download/v1.17.0/warp_lang-1.17.0+cu12-py3-none-manylinux_2_28_x86_64.whl

echo "=== 5. Installing local package and remaining dependencies (mjlab) in editable mode ==/="
pip install -e .

echo "=== 6. Registering Jupyter Kernel ==/="
my_kernels_create "$ENV_NAME" "$KERNEL_DISPLAY"
my_venvs_deactivate

echo "=== Setup complete! Please refresh your Jupyter browser tab. ==/="
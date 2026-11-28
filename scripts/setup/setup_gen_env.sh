#!/bin/bash
# Create the generator conda env ($GEN_ENV, default opse_gen; env.sh / env.local.sh) on a new machine.
#   bash scripts/setup/setup_gen_env.sh
# Python 3.12.13, CUDA 12.8 toolkit + gcc 14.3 from conda (the vLLM/flashinfer JIT links against them), torch 2.8.0+cu128,
# vllm 0.11.0, transformers 4.56.2, ray 2.57.0, flash-attn 2.8.1, then requirements/gen.txt.
set -e
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
source $CONDA_BASE/etc/profile.d/conda.sh
conda create -y -n $GEN_ENV python=3.12.13
conda activate $GEN_ENV
conda install -y -c nvidia -c conda-forge cuda-nvcc=12.8.93 cuda-cudart-dev=12.8.90 cuda-version=12.8 \
  gcc_linux-64=14.3.0 gxx_linux-64=14.3.0
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r $OPSE_ROOT/requirements/gen.txt
# flash-attn 2.8.1 (torch 2.8 / cu12 / cp312): a prebuilt release wheel from github.com/Dao-AILab/flash-attention works too
CUDA_HOME=$CONDA_PREFIX MAX_JOBS=${MAX_JOBS:-16} pip install flash-attn==2.8.1 --no-build-isolation
if [ "${EXACT:-0}" = 1 ]; then pip install --no-deps -r $OPSE_ROOT/requirements/frozen/gen_env_pip_freeze.txt; fi
PYTHONPATH=$OPSE_ROOT:$VERL_GENERATOR python -c "import torch, vllm, transformers, ray, verl, mathruler, flash_attn, opse; \
print(torch.__version__, vllm.__version__, transformers.__version__, ray.__version__, verl.__version__, verl.__file__)"

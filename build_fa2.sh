#!/bin/bash
# Build flash-attn from source (the prebuilt wheel needs GLIBC >= 2.32).
set -e
python -m pip uninstall -y flash-attn flash_attn || true
python -m pip install -U ninja packaging wheel
export FLASH_ATTENTION_FORCE_BUILD=TRUE   # do not download the prebuilt wheel
export FLASH_ATTN_CUDA_ARCHS=80           # RTX 3090 (sm_86) runs sm_80 kernels; fewer archs = faster build
export MAX_JOBS=4                         # each job can take ~8-10 GB RAM
export CUDA_HOME=${CUDA_HOME:-$(dirname $(dirname $(which nvcc)))}
python -m pip install flash-attn --no-build-isolation --no-cache-dir -v
python -c "import flash_attn, flash_attn_2_cuda; print('OK', flash_attn.__version__)"

#!/bin/bash -l
# Development-only: create a private environment from staged wheels and test CUDA.
set -euo pipefail
root=${1:?expected staging directory}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
"$HOME/venvs/hpda-2024a/bin/python" -m venv "$root/cuda-env"
py="$root/cuda-env/bin/python"
"$py" -m pip install --no-index --find-links "$root/wheels" \
  -r "$root/requirements-sa-cuda.txt" "$root/wheels/tsp_hpc-0.1.0-py3-none-any.whl"
"$py" -m pip check
"$py" "$root/sa_cuda_probe.py"
"$py" -m pytest -q "$root/test_cuda_experimental.py"

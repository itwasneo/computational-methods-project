#!/bin/bash -l
set -euo pipefail
root=${1:?expected shared environment directory}
stage=${2:?expected benchmark staging directory}
out="$stage/aion-algorithms-$SLURM_JOB_ID"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
py="$root/cuda-env/bin/python"
"$py" -m pip install --no-index --no-deps --target "$out/package" "$stage/tsp_hpc-0.1.0-py3-none-any.whl" > "$out/install.log"
export PYTHONPATH="$out/package"
"$py" -m pip check > "$out/pip-check.txt"
hostname > "$out/hostname.txt"
lscpu > "$out/lscpu.txt"
sha256sum "$stage/tsp_hpc-0.1.0-py3-none-any.whl" "$stage/solver_comparison_cluster.py" > "$out/input-sha256.txt"
cd "$out"
"$py" "$stage/solver_comparison_cluster.py"

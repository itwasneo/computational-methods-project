#!/bin/bash -l
set -euo pipefail
root=${1:?expected staging root}
stage=${2:?expected NCCL pilot staging directory}
mode=${3:?expected smoke, standard, or large}
out="$stage/$mode-$SLURM_JOB_ID"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH="$root/cooperative-v1/package"
hostname > "$out/hostname.txt"
nvidia-smi > "$out/nvidia-smi.txt"
module spider lib/NCCL/2.22.3-GCCcore-13.3.0-CUDA-12.6.0 > "$out/nccl-module.txt" 2>&1
module load env/development/2024a
module load lib/NCCL/2.22.3-GCCcore-13.3.0-CUDA-12.6.0
module list > "$out/modules-loaded.txt" 2>&1
sha256sum "$stage/sa_nccl_pilot.py" "$stage/sa_multigpu_pilot.py" \
  "$root/cooperative-v1/tsp_hpc-0.1.0-py3-none-any.whl" > "$out/input-sha256.txt"
if [[ $mode == smoke ]]; then
  "$root/cuda-env/bin/python" "$stage/sa_nccl_pilot.py" --cities 32 --chains 8 \
    --proposals 10 --gpus 1 --repeats 1 > "$out/summary.json"
elif [[ $mode == standard ]]; then
  "$root/cuda-env/bin/python" "$stage/sa_nccl_pilot.py" --cities 1024 --chains 4096 \
    --proposals 2048 --gpus 4 --repeats 3 > "$out/summary.json"
elif [[ $mode == large ]]; then
  "$root/cuda-env/bin/python" "$stage/sa_nccl_pilot.py" --cities 4096 --chains 512 \
    --proposals 32768 --gpus 4 --repeats 3 > "$out/summary.json"
else
  echo "unknown mode: $mode" >&2
  exit 2
fi

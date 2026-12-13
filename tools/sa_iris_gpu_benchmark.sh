#!/bin/bash -l
# Production GPU partition, fixed logical work in each launch configuration.
set -euo pipefail
root=${1:?expected staging directory}
out="$root/gpu-benchmark-$SLURM_JOB_ID"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
py="$root/cuda-env/bin/python"
hostname > "$out/hostname.txt"
nvidia-smi > "$out/nvidia-smi.txt"
sha256sum "$root/wheels/tsp_hpc-0.1.0-py3-none-any.whl" "$root/sa_cuda_pilot.py" > "$out/input-sha256.txt"
for block in 64 128 256; do
  "$py" "$root/sa_cuda_pilot.py" --cities 1024 --chains 4096 --proposals 2048 \
    --chunk 512 --threads "$block" --repeats 3 > "$out/block-$block.json"
done

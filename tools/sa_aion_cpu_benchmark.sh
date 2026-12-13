#!/bin/bash -l
# Production batch partition, equal logical work for both CPU configurations.
set -euo pipefail
root=${1:?expected staging directory}
out="$root/cpu-benchmark-$SLURM_JOB_ID"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
py="$root/cuda-env/bin/python"
hostname > "$out/hostname.txt"
lscpu > "$out/lscpu.txt"
sha256sum "$root/wheels/tsp_hpc-0.1.0-py3-none-any.whl" "$root/sa_cpu_comparison.py" > "$out/input-sha256.txt"
for threads in 1 8; do
  "$py" "$root/sa_cpu_comparison.py" --cities 1024 --chains 4096 --proposals 2048 \
    --threads "$threads" --repeats 3 --distance on_demand > "$out/threads-$threads.json"
done

#!/bin/bash -l
set -euo pipefail
root=${1:?expected staging directory}
out="$root/cpu-simd-$SLURM_JOB_ID"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
py="$root/cuda-env/bin/python"
hostname > "$out/hostname.txt"
lscpu > "$out/lscpu.txt"
sha256sum "$root/wheels/tsp_hpc-0.1.0-py3-none-any.whl" "$root/sa_reversal_simd_pilot.py" > "$out/input-sha256.txt"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores "$py" "$root/sa_reversal_simd_pilot.py" > "$out/reversal.json"
"$py" "$root/sa_cpu_multiprocess.py" --cities 1024 --chains 4096 --proposals 2048 \
  --workers 2 --threads 8 --repeats 3 --distance dense > "$out/dense.json"

#!/bin/bash -l
set -euo pipefail
root=${1:?expected staging directory}
run_dir=${2:?expected staged pilot directory}
mode=${3:?expected standard or large}
out="$run_dir/$mode-$SLURM_JOB_ID"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH="$run_dir/package"
hostname > "$out/hostname.txt"
nvidia-smi > "$out/nvidia-smi.txt"
sha256sum "$run_dir/sa_multigpu_pilot.py" "$run_dir/tsp_hpc-0.1.0-py3-none-any.whl" > "$out/input-sha256.txt"
if [[ $mode == standard ]]; then
  "$root/cuda-env/bin/python" "$run_dir/sa_multigpu_pilot.py" --cities 1024 --chains 4096 \
    --proposals 2048 --gpus 4 --repeats 3 > "$out/summary.json"
elif [[ $mode == large ]]; then
  "$root/cuda-env/bin/python" "$run_dir/sa_multigpu_pilot.py" --cities 4096 --chains 512 \
    --proposals 32768 --gpus 4 --repeats 3 > "$out/summary.json"
else
  echo "unknown mode: $mode" >&2
  exit 2
fi

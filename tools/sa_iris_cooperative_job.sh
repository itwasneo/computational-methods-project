#!/bin/bash -l
set -euo pipefail
root=${1:?expected staging directory}
run_dir=${2:?expected cooperative experiment directory}
mode=${3:?expected test, bench, large or large-baseline mode}
out="$run_dir/$mode-$SLURM_JOB_ID"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
py="$root/cuda-env/bin/python"
hostname > "$out/hostname.txt"
nvidia-smi > "$out/nvidia-smi.txt"
sha256sum "$run_dir/tsp_hpc-0.1.0-py3-none-any.whl" "$run_dir/sa_cuda_pilot.py" > "$out/input-sha256.txt"
if [[ $mode == test ]]; then
  "$py" -m pip install --no-index --no-deps --target "$run_dir/package" "$run_dir/tsp_hpc-0.1.0-py3-none-any.whl"
  export PYTHONPATH="$run_dir/package"
  "$py" -m pytest -q -rs "$run_dir/test_cuda_experimental.py"
elif [[ $mode == bench ]]; then
  export PYTHONPATH="$run_dir/package"
  for lanes in 1 4 8 16 32; do
    "$py" "$run_dir/sa_cuda_pilot.py" --cities 1024 --chains 4096 --proposals 2048 \
      --chunk 512 --threads 128 --lanes "$lanes" --repeats 3 > "$out/lanes-$lanes.json"
  done
elif [[ $mode == large || $mode == large-baseline ]]; then
  export PYTHONPATH="$run_dir/package"
  lanes_to_test=(32 8)
  if [[ $mode == large-baseline ]]; then lanes_to_test=(1); fi
  for lanes in "${lanes_to_test[@]}"; do
    "$py" "$run_dir/sa_cuda_pilot.py" --cities 4096 --chains 512 --proposals 32768 \
      --chunk 512 --threads 128 --lanes "$lanes" --repeats 3 > "$out/large-lanes-$lanes.json"
  done
else
  printf 'expected test, bench, large or large-baseline mode, got %s\n' "$mode" >&2
  exit 2
fi

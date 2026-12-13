#!/bin/bash -l
set -euo pipefail
root=${1:?expected shared environment directory}
stage=${2:?expected benchmark staging directory}
mode=${3:-long}
out="$stage/iris-long-$SLURM_JOB_ID"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
py="$root/cuda-env/bin/python"
"$py" -m pip install --no-index --no-deps --target "$out/package" "$stage/tsp_hpc-0.1.0-py3-none-any.whl" > "$out/install.log"
export PYTHONPATH="$out/package"
"$py" -m pip check > "$out/pip-check.txt"
hostname > "$out/hostname.txt"
nvidia-smi > "$out/nvidia-smi.txt"
sha256sum "$stage/tsp_hpc-0.1.0-py3-none-any.whl" "$stage/sa_multigpu_pilot.py" > "$out/input-sha256.txt"
if [[ $mode == smoke ]]; then
  "$py" "$stage/sa_multigpu_pilot.py" --cities 32 --chains 8 \
    --proposals 10 --chunk 10 --lanes 32 --gpus 1 --repeats 1 > "$out/summary.json"
elif [[ $mode == long ]]; then
  "$py" "$stage/sa_multigpu_pilot.py" --cities 4096 --chains 512 \
    --proposals 524288 --chunk 512 --lanes 32 --gpus 4 --repeats 3 > "$out/summary.json"
elif [[ $mode == minute ]]; then
  "$py" "$stage/sa_multigpu_pilot.py" --cities 4096 --chains 512 \
    --proposals 4194304 --chunk 4096 --lanes 32 --gpus 4 --repeats 3 > "$out/summary.json"
elif [[ $mode == minute-v2 ]]; then
  "$py" "$stage/sa_multigpu_pilot.py" --cities 4096 --chains 512 \
    --proposals 12582912 --chunk 8192 --lanes 32 --gpus 4 --repeats 3 > "$out/summary.json"
else
  echo "unknown mode: $mode" >&2
  exit 2
fi

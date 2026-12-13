#!/bin/bash -l
set -euo pipefail
root=${1:?expected staging directory}
out="$root/cpu-multiprocess-$SLURM_JOB_ID"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
py="$root/cuda-env/bin/python"
hostname > "$out/hostname.txt"
lscpu > "$out/lscpu.txt"
sha256sum "$root/wheels/tsp_hpc-0.1.0-py3-none-any.whl" "$root/sa_cpu_multiprocess.py" > "$out/input-sha256.txt"
if [[ ${2:-} == large ]]; then
  cities=4096 chains=512 proposals=32768
  specs=(1:8 2:8 4:8 8:8)
else
  cities=1024 chains=4096 proposals=2048
  specs=(1:1 1:8 2:8)
fi
for spec in "${specs[@]}"; do
  workers=${spec%:*}
  threads=${spec#*:}
  "$py" "$root/sa_cpu_multiprocess.py" --cities "$cities" --chains "$chains" --proposals "$proposals" \
    --workers "$workers" --threads "$threads" --repeats 3 --distance on_demand \
    > "$out/workers-$workers-threads-$threads.json"
done

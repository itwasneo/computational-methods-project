#!/bin/bash -l
set -euo pipefail
root=${1:?expected staging directory}
run_dir=${2:?expected SIMD experiment directory}
out="$run_dir/compare-$SLURM_JOB_ID"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
py="$root/cuda-env/bin/python"
candidate="$run_dir/tsp_hpc-0.1.0-py3-none-any.whl"
"$py" -m pip install --no-index --no-deps --target "$out/package" "$candidate"
sha256sum "$root/wheels/tsp_hpc-0.1.0-py3-none-any.whl" "$candidate" \
  "$root/sa_cpu_multiprocess.py" "$run_dir/sa_reversal_simd_pilot.py" > "$out/input-sha256.txt"
hostname > "$out/hostname.txt"
lscpu > "$out/lscpu.txt"
PYTHONPATH="$out/package" srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores \
  "$py" "$run_dir/sa_reversal_simd_pilot.py" > "$out/reversal.json"

for spec in 1024:4096:2048:dense 4096:512:32768:on_demand; do
  IFS=: read -r cities chains proposals distance <<< "$spec"
  for variant in scalar vector vector scalar; do
    package=""
    if [[ $variant == vector ]]; then package="$out/package"; fi
    report=$(mktemp "$out/$cities-$variant-XXXXXX.json")
    PYTHONPATH="$package" "$py" "$root/sa_cpu_multiprocess.py" --cities "$cities" \
      --chains "$chains" --proposals "$proposals" --distance "$distance" \
      --workers 2 --threads 8 --repeats 2 > "$report"
  done
done

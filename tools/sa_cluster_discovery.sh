#!/bin/bash -l
# Short development-only hardware and toolchain discovery, not a benchmark.
set -u
hostname
date -Is
printf 'job=%s cpus=%s visible_gpus=%s\n' "${SLURM_JOB_ID:-none}" \
  "${SLURM_CPUS_PER_TASK:-none}" "${CUDA_VISIBLE_DEVICES:-none}"
grep Cpus_allowed_list /proc/self/status
lscpu
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
  nvidia-smi topo -m
fi
if type module >/dev/null 2>&1; then
  module list 2>&1
  module spider CUDA 2>&1
  module spider NCCL 2>&1
  module spider Python 2>&1
else
  printf 'module command unavailable\n'
fi
command -v python3
python3 --version
if test -x "$HOME/venvs/hpda-2024a/bin/python"; then
  "$HOME/venvs/hpda-2024a/bin/python" --version
fi

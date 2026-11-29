#!/bin/bash
# Per-rank GPU binding for Cray PALS mpiexec on Polaris (used by run_mpi in lib/common.sh):
#   mpiexec -n N --ppn 4 --cpu-bind depth --depth 16 experiments/polaris/set_gpu_per_rank.sh CMD...
# Polaris GPUs are assigned in reverse order of the local rank because of the CPU/GPU topology, see the Polaris
# device affinity notes: https://www.alcf.anl.gov/support/user-guides/polaris/hardware-overview/machine-overview/index.html
num_gpus="${GPUS_PER_NODE:-4}"
gpu=$((num_gpus - 1 - PMI_LOCAL_RANK % num_gpus))
export CUDA_VISIBLE_DEVICES=$gpu
export PYTHONUNBUFFERED=1
echo "RANK= ${PMI_RANK} LOCAL_RANK= ${PMI_LOCAL_RANK} gpu= ${gpu}"
exec "$@"

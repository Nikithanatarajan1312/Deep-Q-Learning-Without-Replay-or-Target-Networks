#!/bin/bash -l
#SBATCH --job-name=minatar
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/minatar_%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repo root}"
module purge
module load GCC/13.2.0 OpenMPI/4.1.6 PyTorch/2.7.0
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/logs/matplotlib"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u -m scripts.run_remaining "$@" --jobs "$SLURM_CPUS_PER_TASK" --retry-incomplete

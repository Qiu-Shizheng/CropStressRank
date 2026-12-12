#!/bin/bash
#SBATCH --job-name=rice_v2_meta
#SBATCH --partition=q04,q05
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=00:12:00
#SBATCH --export=HOME
#SBATCH --output=research/data/rice_recovery_v2/extract_%j.log
set -eu
umask 077
case "${SLURM_JOB_PARTITION}" in
    q04|q05) ;;
    *) exit 2 ;;
esac
export PATH="$HOME/miniconda3/envs/plant_fm_r_minimal/bin:/usr/bin:/bin"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" LC_ALL=C
cd "$SLURM_SUBMIT_DIR"
run="research/data/rice_recovery_v2/run_${SLURM_JOB_ID}"
/usr/bin/python3 -B research/phytoadapt/rice_recovery_v2_verify.py
export TMPDIR="$PWD/$run"
Rscript --vanilla research/phytoadapt/extract_rice_metadata.R \
    "$run/GSE313726_OsLeafStressIntegrated.rds" "$run/metadata"

#!/bin/bash
#SBATCH --job-name=geneoh_cpu
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# usage: sbatch cpu_geneoh.sh script.py args...   (CPU-only helpers in the geneoh env)
module --force purge; module load StdEnv/2023 gcc/12.3 cuda/12.2 python/3.11.5 opencv/4.11.0
source $SCRATCH/venvs/geneoh/bin/activate
export PYTHONWARNINGS=ignore
cd $PP/04_baselines/geneoh
python -u "$@"

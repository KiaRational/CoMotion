#!/bin/bash
#SBATCH --job-name=geneoh_run
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# usage: sbatch run_geneoh.sh <predict_script.sh> <reconstruct_script.sh>   (scripts are run from the repo root)
module --force purge; module load StdEnv/2023 gcc/12.3 cuda/12.2 python/3.11.5 opencv/4.11.0
source $SCRATCH/venvs/geneoh/bin/activate
export PYTHONWARNINGS=ignore
# GeneOH scripts do `export PYTHONPATH=.`, which drops the module-provided site dirs (scipy-stack, opencv);
# persist them via a .pth file so they stay importable.
SP=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
echo "$PYTHONPATH" | tr ':' '\n' | grep -v '^$' > $SP/cvmfs_module_paths.pth
cd $P/third_party/GeneOH-Diffusion
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for s in "$@"; do echo "===== $s  $(date +%T)"; bash "$s" 2>&1 | grep -v -E "^\s*$" | tail -40; echo "===== done $s  $(date +%T)"; done

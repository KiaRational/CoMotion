#!/bin/bash
#SBATCH --job-name=comotion_train
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
# usage: RUN=<name> DATA=<data_dir> sbatch --export=ALL model/train.sh [extra train.py args]   (resumable: resubmit)
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
DATA=${DATA:-$P/data/handover_v2}; RUN=${RUN:-unet_v0}
python -u $CM/model/train.py --data $DATA --out $P/runs/$RUN "$@"

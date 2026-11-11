#!/bin/bash
#SBATCH --job-name=comotion_sample
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
# usage: RUN=<name> DATA=<data_dir> sbatch --export=ALL model/sample.sh [extra sample.py args]
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
DATA=${DATA:-$P/data/handover_v2}; RUN=${RUN:-unet_v0}
python -u $CM/model/sample.py --ckpt $P/runs/$RUN/last.pt --data $DATA --out $P/runs/$RUN/samples "$@"

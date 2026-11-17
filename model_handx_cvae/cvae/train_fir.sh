#!/bin/bash
#SBATCH --job-name=cvae_train
#SBATCH --account=def-mabdalla
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%j.out

# cd ~/scratch/pcgml && mkdir -p logs
# RUN=cvae_v1 MAXMIN=170 sbatch model/cvae/train_fir.sh
module load StdEnv/2023 python/3.12
source ~/envs/diffusion/bin/activate
ROOT=${ROOT:-$HOME/scratch/pcgml}
CODE=${CODE:-$ROOT/model}
DATA=${DATA:-$ROOT/data/handover_v3}
RUN=${RUN:-cvae_v1}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u $CODE/cvae/train.py --data $DATA --out $ROOT/runs/$RUN --max_minutes ${MAXMIN:-170} --workers 5 "$@"

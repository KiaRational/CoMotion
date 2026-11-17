#!/bin/bash
#SBATCH --job-name=handx_train
#SBATCH --account=def-mabdalla
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%j.out

# cd ~/scratch/pcgml && mkdir -p logs
# RUN=joint_v1 MODE=joint MAXMIN=170 sbatch --time=3:00:00 model/train_fir.sh

# Faster queue: a 40 GB slice instead of a full H100:  sbatch --gpus=nvidia_h100_80gb_hbm3_3g.40gb:1 model/train_fir.sh
module load StdEnv/2023 python/3.12
source ~/envs/diffusion/bin/activate
ROOT=${ROOT:-$HOME/scratch/pcgml}
CODE=${CODE:-$ROOT/model}
DATA=${DATA:-$ROOT/data/handover_v3}
RUN=${RUN:-joint_v1}; MODE=${MODE:-joint}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u $CODE/train.py --data $DATA --out $ROOT/runs/$RUN --mode $MODE --max_minutes ${MAXMIN:-170} --workers 5 "$@"

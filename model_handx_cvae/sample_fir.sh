#!/bin/bash
#SBATCH --job-name=handx_sample
#SBATCH --account=def-mabdalla
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
# Generate samples from a trained run (same clips for every run with the same --seed/--n):
#   RUN=joint_v1 sbatch handx/sample_fir.sh
#   RUN=indep_v1 sbatch handx/sample_fir.sh --tasks gen
# Extra sample.py options go at the end (--n, --k, --tasks, --cfg, --split ...).
module load StdEnv/2023 python/3.12
source ~/venvs/handx/bin/activate
ROOT=${ROOT:-$HOME/scratch/PCGML}
CODE=${CODE:-$ROOT/handx}
DATA=${DATA:-$ROOT/data/handover_v3}
RUN=${RUN:-joint_v1}; CKPT=${CKPT:-best.pt}
python -u $CODE/sample.py --ckpt $ROOT/runs/$RUN/$CKPT --data $DATA --out $ROOT/runs/$RUN/samples "$@"

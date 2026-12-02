#!/bin/bash
#SBATCH --job-name=eval_report
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
# FID / diversity / novelty / reaction ADE + the merged table -> runs/eval_report.md
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
python -u $CM/model/eval_dist.py --data $P/data/handover_v3 --runs $P/runs --gt $P/runs/cond12_v3/ev_plain/gt \
  --models ${MODELS:-cond12_v3:DDPM,cond12_fm_v3:FM,cond12_v3_hold:DDPM-hold} --out $P/runs/eval_report.md

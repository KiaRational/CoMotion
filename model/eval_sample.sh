#!/bin/bash
#SBATCH --job-name=eval_sample
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%A_%a.out
# Evaluation sampling, one array task per (model, setup):  sbatch --array=0-7 model/eval_sample.sh
#   setups  plain | proj (projection, last 4 steps) | guide (phase-aware guidance) | gp (guidance + projection)
#   joint   K samples per test window (diversity, all physics metrics)
#   robot / human   reaction: the other agent + object given (reaction ADE), 1 sample
# Output: runs/<run>/ev_<setup>/{joint,robot,human}; the recorded windows go to runs/<first run>/ev_plain/gt.
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
DATA=$P/data/handover_v3; N=${N:-64}; K=${K:-4}; SPLIT=${SPLIT:-test}
RUNS=(${RUNS:-cond12_v3 cond12_fm_v3}); SETUPS=(${SETUPS:-plain proj guide gp}); NS=${#SETUPS[@]}
i=${SLURM_ARRAY_TASK_ID:-0}; RUN=${RUNS[$((i / NS))]}; S=${SETUPS[$((i % NS))]}
G="--guide 1 --guide_lr 1.0 --guide_iters 3"
case $S in plain) A="";; proj) A="--project 4";; guide) A="$G";; gp) A="$G --project 4";;
  gpr) A="$G --project 4 --hand_only 1 --w_rest ${W_REST:-1.0}";; esac   # gpr: hand-only contacts + object rest (no magnet)
O=$P/runs/$RUN/ev_$S; rm -rf $O; echo "== $RUN $S $A"; date
C="python -u $CM/model/sample.py --ckpt $P/runs/$RUN/${CKPT:-last.pt} --data $DATA --split $SPLIT --out $O --n $N $A"
$C --modes joint --k $K --batch 8 2>&1 | grep -vE "guide \{|windows$" ; date
M=robot,human; [ $i = 0 ] && M=gt,robot,human
$C --modes $M --k 1 --batch 32 2>&1 | grep -vE "guide \{|windows$"; date
ls $O

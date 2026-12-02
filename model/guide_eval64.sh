#!/bin/bash
#SBATCH --job-name=guide_eval64
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%j.out
# Larger evaluation (64 held-out clips, both directions): baseline / projection / phase-aware guidance / guidance + projection.
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
DATA=$P/data/handover_v3; N=${N:-64}
G="--guide 1 --guide_lr 1.0 --guide_iters 3"
for RUN in cond12_v3 cond12_fm_v3; do
  for cfg in "e_base|" "e_proj|--project 4" "e_guide|$G" "e_guide_proj|$G --project 4"; do
    T=${cfg%%|*}; A=${cfg#*|}; rm -rf $P/runs/$RUN/$T; echo "== $RUN $T $A"; date
    [ $T = e_base ] && M=gt,joint || M=joint
    python -u $CM/model/sample.py --ckpt $P/runs/$RUN/last.pt --data $DATA --out $P/runs/$RUN/$T --n $N --modes $M $A 2>&1 | grep -E "guide \{|Error|Traceback"
  done
done
date

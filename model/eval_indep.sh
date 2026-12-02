#!/bin/bash
#SBATCH --job-name=eval_indep
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
# Independent-agents baseline (indep_human / indep_robot / indep_object, each sees only the start pose), same test
# windows and K as eval_sample.sh. Written as runs/indep_eval/ev_plain/joint; robot/ human link to the same samples
# (each agent ignores its partner, so its error is the non-reactive reference for the reaction ADE).
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
O=$P/runs/indep_eval/ev_plain; rm -rf $O
python -u $CM/model/sample.py --indep $P/runs/indep_human/last.pt,$P/runs/indep_robot/last.pt,$P/runs/indep_object/last.pt \
  --data $P/data/handover_v3 --split test --out $O --n ${N:-64} --modes indep --k ${K:-4} --batch 8 2>&1 | grep -vE "windows$"
mv $O/indep $O/joint && ln -s joint $O/robot && ln -s joint $O/human && ls -la $O

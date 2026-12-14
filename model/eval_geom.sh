#!/bin/bash
#SBATCH --job-name=eval_geom
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%A_%a.out
# Physics / hand-over metrics (evaluate.py), one array task per (model, setup) joint dir; task 4*len(RUNS) = recorded gt.
#   RUNS="cond12_v3 cond12_fm_v3" sbatch --array=0-8 model/eval_geom.sh
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
RUNS=(${RUNS:-cond12_v3 cond12_fm_v3}); SETUPS=(${SETUPS:-plain proj guide gp}); NS=${#SETUPS[@]}
GT=$P/runs/cond12_v3/ev_plain/gt; i=${SLURM_ARRAY_TASK_ID:-0}
if [ $i -ge $((NS * ${#RUNS[@]})) ]; then D=$GT; O=$P/runs/cond12_v3/ev_plain/eval_gt${OSUF}.jsonl
else D=$P/runs/${RUNS[$((i / NS))]}/ev_${SETUPS[$((i % NS))]}/joint; O=$(dirname $D)/eval_joint${OSUF}.jsonl; fi
echo "== $D"; date
cd $G && python -u $CM/model/evaluate.py $D $P/data/role_swap_v1/object_model $G/visualize_dataset/mano_model_np $O --gt $GT 2>&1 | grep -v -i warn
python - <<PY
import json; x=[json.loads(l) for l in open("$O")]; e=[r for r in x if "error" in r]
print(len(x), "sequences,", len(e), "errors", e[:2])
PY
date

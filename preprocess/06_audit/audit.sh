#!/bin/bash
#SBATCH --job-name=audit
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=3:00:00
#SBATCH --output=logs/audit/%x_%A_%a.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# usage: sbatch audit.sh <subject> ...          (single job)
#    or: sbatch --array=0-N audit.sh            (subjects split round-robin over array tasks; N+1 tasks)
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
G=$P/DexH2R/GraspAndMotionet; D=$P/DexH2R/dataset
ROOT=${AUDIT_ROOT:-$D/DexH2R_motion}; OUTD=${AUDIT_OUT:-$P/logs/audit}; mkdir -p $OUTD
if [ $# -gt 0 ]; then SUBJ="$@"; TAG=manual_$SLURM_JOB_ID
else
  ALL=($(ls -d $D/DexH2R_motion/[0-9]* | xargs -n1 basename | sort -n)); N=$SLURM_ARRAY_TASK_COUNT; SUBJ=""
  for i in "${!ALL[@]}"; do (( i % N == SLURM_ARRAY_TASK_ID )) && SUBJ="$SUBJ ${ALL[$i]}"; done; TAG=task$SLURM_ARRAY_TASK_ID
fi
echo "subjects:$SUBJ"
cd $G
python -u $PP/06_audit/audit.py $ROOT $D/object_model $G/visualize_dataset/mano_model_np \
  $OUTD/audit_$TAG.jsonl $SUBJ 2>&1 | grep -v -i -E "warn|torch.load = "

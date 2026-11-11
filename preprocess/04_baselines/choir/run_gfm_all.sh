#!/bin/bash
#SBATCH --job-name=gfm_all
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=4:00:00
#SBATCH --output=logs/gfm_all/%x_%A_%a.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# CHOIR stage-2 GFM on every DexH2R sequence; subjects split round-robin over the array; resumable.
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/gfm/bin/activate
export PYTHONWARNINGS=ignore
D=$P/DexH2R/dataset
ALL=($(ls -d $D/DexH2R_motion/[0-9]* | xargs -n1 basename | sort -n)); SUBJ=""
for i in "${!ALL[@]}"; do (( i % SLURM_ARRAY_TASK_COUNT == SLURM_ARRAY_TASK_ID )) && SUBJ="$SUBJ ${ALL[$i]}"; done
echo "subjects:$SUBJ"
cd $PP/04_baselines/choir
python -u run_gfm.py $D/DexH2R_motion $D/object_model $P/DexH2R/GraspAndMotionet/visualize_dataset/mano_model_np \
  $D/DexH2R_gfm $SUBJ

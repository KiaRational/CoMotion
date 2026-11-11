#!/bin/bash
#SBATCH --job-name=refine_v21_all
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=7:00:00
#SBATCH --output=logs/refine_all/%x_%A_%a.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# Optimiser v2.1 on every episode: start from CHOIR-GFM output, anchor to raw, raw fallback when flagged.
# One subject per array task; resumable (skips episodes with refine_v2.json).
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
G=$P/DexH2R/GraspAndMotionet; D=$P/DexH2R/dataset
ALL=($(ls -d $D/DexH2R_motion/[0-9]* | xargs -n1 basename | sort -n)); S=${ALL[$SLURM_ARRAY_TASK_ID]}
echo "subject $S"
export INIT_ROOT=$D/DexH2R_gfm
cd $G
python -u $PP/05_refine/refine_v2.py $D/DexH2R_motion $D/object_model $G/visualize_dataset/mano_model_np \
  $D/object_sdf_v2 $D/DexH2R_refined_v21 $P/logs/refine_all/metrics_$S.jsonl $S 2>&1 | grep -v -i -E 'warn|torch.load = '

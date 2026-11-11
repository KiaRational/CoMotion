#!/bin/bash
#SBATCH --job-name=refine_v2
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# usage: [INIT_ROOT=...] OUT_ROOT=... sbatch --export=ALL refine_v2.sh <metrics.jsonl> seq|subject ...
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
G=$P/DexH2R/GraspAndMotionet; D=$P/DexH2R/dataset
M=$1; shift
cd $G
python -u $PP/05_refine/refine_v2.py $D/DexH2R_motion $D/object_model $G/visualize_dataset/mano_model_np \
  $D/object_sdf_v2 ${OUT_ROOT:-$D/DexH2R_refined_v2_test} $M "$@" 2>&1 | grep -v -i -E 'warn|torch.load = '

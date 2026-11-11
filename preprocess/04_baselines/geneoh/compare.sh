#!/bin/bash
#SBATCH --job-name=compare
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0:40:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# usage: sbatch compare.sh <out.json> subj/obj/seq ...
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
G=$P/DexH2R/GraspAndMotionet; D=$P/DexH2R/dataset
OUT=$1; shift
cd $G
python -u $PP/04_baselines/geneoh/compare.py $D/DexH2R_motion $D/object_model $G/visualize_dataset/mano_model_np \
  $D/DexH2R_refined_test $P/geneoh_io $OUT "$@" 2>&1 | grep -v -i -E "warn|torch.load = "

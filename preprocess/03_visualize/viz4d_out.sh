#!/bin/bash
#SBATCH --job-name=viz4d
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# usage: sbatch viz4d.sh subj/obj/seq ...
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
G=$P/DexH2R/GraspAndMotionet
export REFINED=${REFINED:-} GENEOH_IO=${GENEOH_IO:-}
cd $G   # repo hand model resolves assets relative to cwd
python -u $PP/03_visualize/viz4d.py $P/DexH2R/dataset/DexH2R_motion $P/DexH2R/dataset/object_model \
  $G/visualize_dataset/mano_model_np $PP/03_visualize/template.html ${OUTDIR:-$P/viz_out/viz4d} "$@" 2>&1 | grep -v -i warn

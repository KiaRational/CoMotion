#!/bin/bash
#SBATCH --job-name=to_geneoh
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:20:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
python -I -u $PP/04_baselines/geneoh/to_geneoh.py $P/DexH2R/dataset/DexH2R_motion $P/DexH2R/dataset/object_model \
  $P/DexH2R/GraspAndMotionet/visualize_dataset/mano_model_np $P/geneoh_io/input "$@" 2>&1 | grep -v -i warn

#!/bin/bash
#SBATCH --job-name=comotion_check
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
# usage: RUNS="unet_v0 tf_v0" TAG=samples_50k_f sbatch --export=ALL CoMotion/model/check_consistency.sh
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
G=$P/DexH2R/GraspAndMotionet
for r in ${RUNS:-unet_v0 tf_v0}; do
  python -u $CM/model/check_consistency.py $P/data/handover_v2 val $G/visualize_dataset/mano_model_np \
    $P/DexH2R/dataset/object_model $P/runs/$r/${TAG:-samples_50k_f} 2>&1 | grep -v -i warn
done

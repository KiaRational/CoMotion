#!/bin/bash
#SBATCH --job-name=compare_v2
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
G=$P/DexH2R/GraspAndMotionet; D=$P/DexH2R/dataset
cd $G
python -u $PP/05_refine/compare_v2.py $D/DexH2R_motion $D/object_model $G/visualize_dataset/mano_model_np "$@" 2>&1 | grep -v -i -E "warn|torch.load = "

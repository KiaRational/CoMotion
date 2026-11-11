#!/bin/bash
#SBATCH --job-name=dexh2r_survey
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge
module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
python -I $PP/02_inspect/survey.py $P/data_root/23 $P/DexH2R/dataset/object_model \
  $P/DexH2R/GraspAndMotionet/visualize_dataset/mano_model_np $P/logs/survey_23.json

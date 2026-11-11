#!/bin/bash
#SBATCH --job-name=dexh2r_stats
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
python -I -u $PP/02_inspect/stats_all.py $P/DexH2R/dataset/DexH2R_motion $P/DexH2R/dataset/object_model \
  $P/DexH2R/GraspAndMotionet/visualize_dataset/mano_model_np $P/logs/stats_all.json 2>&1 | grep -v -i warn

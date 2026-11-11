#!/bin/bash
#SBATCH --job-name=hand_plaus
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
G=$P/DexH2R/GraspAndMotionet
cd $G
python -u $PP/02_inspect/hand_plausibility.py $P/DexH2R/dataset/DexH2R_motion $P/DexH2R/dataset/object_model \
  $G/visualize_dataset/mano_model_np $P/logs/hand_plausibility.json 0/guava_blended_juice/0 0/guava_blended_juice/1 1/guava_blended_juice/0 1/guava_blended_juice/1 2/guava_blended_juice/0 2/guava_blended_juice/1 3/guava_blended_juice/0 3/guava_blended_juice/1 4/guava_blended_juice/0 4/guava_blended_juice/1 5/guava_blended_juice/0 5/guava_blended_juice/1 6/guava_blended_juice/0 6/guava_blended_juice/1 7/guava_blended_juice/0 7/guava_blended_juice/1 8/guava_blended_juice/0 8/guava_blended_juice/1 9/guava_blended_juice/0 9/guava_blended_juice/1 10/guava_blended_juice/0 10/guava_blended_juice/1 11/guava_blended_juice/0 11/guava_blended_juice/1 12/guava_blended_juice/0 12/guava_blended_juice/1 13/guava_blended_juice/0 13/guava_blended_juice/1 14/guava_blended_juice/0 14/guava_blended_juice/1 15/guava_blended_juice/0 15/guava_blended_juice/1 16/guava_blended_juice/0 16/guava_blended_juice/1 17/guava_blended_juice/0 17/guava_blended_juice/1 18/guava_blended_juice/0 18/guava_blended_juice/1 19/guava_blended_juice/0 19/guava_blended_juice/1 20/ice_black_tea/0 20/ice_black_tea/1 21/guava_blended_juice/0 21/guava_blended_juice/1 23/coconut_milk/0 23/coconut_milk/1 24/guava_blended_juice/0 24/guava_blended_juice/1 25/guava_blended_juice/0 25/guava_blended_juice/1 26/oreo_medium/0 26/oreo_medium/1 27/guava_blended_juice/0 27/guava_blended_juice/1 28/guava_blended_juice/0 28/guava_blended_juice/1 29/guava_blended_juice/0 29/guava_blended_juice/1 30/guava_blended_juice/0 30/guava_blended_juice/1 31/guava_blended_juice/0 31/guava_blended_juice/1 32/guava_blended_juice/0 32/guava_blended_juice/1 33/guava_blended_juice/0 33/guava_blended_juice/1 34/natural_mineral_water/0 34/natural_mineral_water/1 35/guava_blended_juice/0 35/guava_blended_juice/1 36/drain_cleaner/0 36/drain_cleaner/1 37/guava_blended_juice/0 37/guava_blended_juice/1 39/door_toy/0 39/door_toy/1  2>&1 | grep -v -i warn

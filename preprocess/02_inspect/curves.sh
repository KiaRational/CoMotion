#!/bin/bash
#SBATCH --job-name=dexh2r_curves
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:15:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
python -I $PP/02_inspect/curves.py $P/data_root/23 $P/DexH2R/dataset/object_model \
  $P/DexH2R/GraspAndMotionet/visualize_dataset/mano_model_np big_milk/0 body_wash/0 bathroom_cleaner/1 air_duster/0 2>&1 | grep -v -i warn

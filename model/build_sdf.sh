#!/bin/bash
#SBATCH --job-name=build_sdf
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
# usage: DATA=<data_dir> OBJ=<obj_model_dir> sbatch --export=ALL CoMotion/model/build_sdf.sh
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
python -u $CM/model/build_sdf.py ${DATA:-$P/data/handover_v2} ${OBJ:-$D/object_model} 96 2>&1 | grep -v -i warn

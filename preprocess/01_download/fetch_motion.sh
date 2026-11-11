#!/bin/bash
#SBATCH --job-name=dexh2r_fetch
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# usage: sbatch fetch_motion.sh [subject ...]   (no args = all subjects)
module --force purge; module load StdEnv/2023 python/3.12.4
python -I -u $PP/01_download/fetch_motion.py $P/dl_meta/subject_ids.txt $P/DexH2R/dataset/DexH2R_motion "$@"
du -sh $P/DexH2R/dataset/DexH2R_motion

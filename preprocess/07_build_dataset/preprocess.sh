#!/bin/bash
#SBATCH --job-name=preprocess
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
D=$P/DexH2R/dataset; G=$P/DexH2R/GraspAndMotionet; OUT=${PREP_OUT:-$P/data/handover_v2}   # PREP_LIMIT=N for a smoke test on N sequences
cd $G
python -u $PP/07_build_dataset/preprocess.py $D/DexH2R_refined_v21 $D/object_model $G/visualize_dataset/mano_model_np \
  $P/logs/audit_refined/quality.csv $D/dataset_split.json $OUT 2>&1 | grep -v -i -E "warn|torch.load = "
echo ===== VERIFY; python -u $PP/07_build_dataset/verify_prep.py $OUT $D/DexH2R_refined_v21 $G/visualize_dataset/mano_model_np 20 2>&1 | grep -v -i warn
echo ===== LOADER; python -u $PP/07_build_dataset/dataset.py $OUT
du -sh $OUT

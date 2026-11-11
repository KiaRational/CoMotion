#!/bin/bash
#SBATCH --job-name=quality_stats
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:20:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4 scipy-stack
L=$P/logs; A=$PP/06_audit
python -I $A/classify.py $L/audit_raw2 $L/audit_raw2/quality
echo; echo ===== REFINED; python -I $A/classify.py $L/audit_refined $L/audit_refined/quality $L/refine_all
echo; echo ===== STATS; python -I $A/dataset_stats.py $L/audit_raw2 $L/audit_refined $L/audit_raw2/quality.csv $L/audit_refined/quality.csv $P/DexH2R/dataset/dataset_split.json $L/refine_all $L/dataset_stats

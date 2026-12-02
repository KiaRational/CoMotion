#!/bin/bash
#SBATCH --job-name=guide_sweep
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
# Calibration on recorded clips + guidance-strength sweep (no projection), DDPM and flow matching, 16 held-out clips.
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
DATA=$P/data/handover_v3
python -u $CM/model/check_guide.py --data $DATA --n 64 2>&1 | grep -E "recorded clips|batch"
# name:lr:iters:w
for cfg in ${CFGS:-g1:5e-3:3:1e-2 g2:1e-2:5:1e-2 g3:1e-2:5:1e-1 g4:2e-2:10:1e-1}; do
  IFS=: read nm lr it w <<< "$cfg"
  for RUN in cond12_v3 cond12_fm_v3; do
    T=samples_guide_$nm; rm -rf $P/runs/$RUN/$T; echo "== $RUN $T lr=$lr iters=$it w=$w"
    python -u $CM/model/sample.py --ckpt $P/runs/$RUN/last.pt --data $DATA --out $P/runs/$RUN/$T --n 16 --modes joint \
      --guide 1 --guide_lr $lr --guide_iters $it --guide_w $w --project ${PJ:-0} 2>&1 | grep -E "guide|Error|Traceback"
  done
done

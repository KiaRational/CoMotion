#!/bin/bash
#SBATCH --job-name=guide_eval
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%j.out
# Phase-aware guidance: calibration on recorded clips, then sample the 16 held-out clips (same seed / windows as
# samples_final) for DDPM and flow matching, guidance only and guidance + projection.
# usage: TAGS="..." sbatch CoMotion/model/guide_eval.sh [extra sample.py args]
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
DATA=$P/data/handover_v3; SUF=${SUF:-}
[ -n "$CALIB" ] && python -u $CM/model/check_guide.py --data $DATA 2>&1 | grep -v -i warn
[ -n "$CALIB_ONLY" ] && exit 0
for RUN in cond12_v3 cond12_fm_v3; do
  for PJ in 0 4; do
    T=samples_guide${SUF}$([ $PJ = 4 ] && echo _p4); rm -rf $P/runs/$RUN/$T
    echo "== $RUN $T"; date
    python -u $CM/model/sample.py --ckpt $P/runs/$RUN/last.pt --data $DATA --out $P/runs/$RUN/$T --n 16 --modes joint \
      --guide 1 --project $PJ "$@" 2>&1 | grep -v -i warn
    date
  done
done

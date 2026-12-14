#!/bin/bash
# DexH2R hand-over motions (human part) -> v2d FlashSAC (Sharpa hand tracks the human hand + object), login-node driver.
# Chain: phys assets (hmd_dx -> hmd_dx_phys) -> one FlashSAC training per sequence (v2d reward recipe, curriculum
# tracking_250m_task2, as the last v2d runs) -> official evaluation of the last checkpoint -> rollout videos.
# Prerequisite: export.sbatch + convert.sbatch (robot/hmd_dx). Run: bash submit_sac.sh  (job ids -> sac_runs.tsv)
set -euo pipefail
cd /home/kghasemz/v2d-vulcan/robot
D=/scratch/kghasemz/PCGML/CoMotion/sim/v2d; R=/scratch/kghasemz/v2d
SEQS=(${SEQS:-dx_rec_watering dx_gen_watering dx_rec_bottle dx_gen_bottle dx_rec_cube dx_gen_cube})
HMDF=$R/robot/hmd_dx_phys; CURR=${CURR:-tracking_250m_task2}; EXTRA="sim.fps=15.0 task.motion_speed=1.0"
LOG=$D/sac_runs.tsv; : > $LOG
p=$(sbatch --parsable $D/phys.sbatch "${SEQS[@]}")
VL=$D/sac_videos.txt; : > $VL; TR=()
for S in "${SEQS[@]}"; do
  t=$(FC_SRC=$R/fc_src_rewards APPTAINERENV_SEQ=$S APPTAINERENV_NAME=${S}_sac APPTAINERENV_HMD=$HMDF APPTAINERENV_EXTRA="$EXTRA" \
      APPTAINERENV_CURR=$CURR APPTAINERENV_HUMAN_MOTION_DATA_DIR=$HMDF sbatch --parsable --time=7:00:00 --exclude=rack02-06 \
      --dependency=afterok:$p --job-name=dx-sac run_fc.sbatch $HOME/v2d-vulcan/robot/cmds/train_v2d_reward_hmd.sh)
  e=$(APPTAINERENV_NAME=${S}_sac APPTAINERENV_HUMAN_MOTION_DATA_DIR=$HMDF sbatch --parsable --time=1:00:00 --exclude=rack02-06 \
      --dependency=afterany:$t --job-name=dx-ev run_fc.sbatch $HOME/v2d-vulcan/robot/cmds/eval_last.sh)
  echo "${S}_sac $HMDF" >> $VL; TR+=($t); echo -e "$S\tsac=$t\teval=$e" | tee -a $LOG
done
v=$(APPTAINERENV_LIST=$VL sbatch --parsable --time=3:00:00 --exclude=rack02-06 --dependency=afterany:$(IFS=:; echo "${TR[*]}") \
    --job-name=dx-vid run_fc.sbatch $HOME/v2d-vulcan/robot/cmds/video_last_list.sh)
echo -e "phys=$p\tvideos=$v" | tee -a $LOG

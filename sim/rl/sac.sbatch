#!/bin/bash
#SBATCH --job-name=ho_sac --account=aip-mtaylor3 --gres=gpu:l40s:1 --cpus-per-task=8 --mem=64G --time=8:00:00
#SBATCH --output=/scratch/kghasemz/PCGML/logs/%x_%j.out
# Human->robot hand-over SAC (handover_sac.py) on one clip: train, then evaluate the last checkpoint (512 worlds) and
# render a policy video (1 world).  CLIP=<name in sim_out_sac/clips> [NE=256 ITERS=40000 EXTRA=...] sbatch sac.sbatch
P=/scratch/kghasemz/PCGML; S=$P/sim_out_sac; OUT=$S/sac/${RUN:-$CLIP}; mkdir -p $OUT
cd $P/CoMotion/sim/rl
mesh=$(grep -A2 "\"name\": \"$CLIP\"" $S/clips.json | grep -o '"mesh": "[^"]*"' | cut -d'"' -f4)
R=/scratch/kghasemz/isaaclab/v6/run.sh; A="--clip $S/clips/$CLIP.npz --urdf $S/shadow_rh.urdf --mesh $mesh --out $OUT"
filt() { grep -aE "^\[sac\]|Traceback|Error|error:|File \"/scratch|line [0-9]+" | grep -v "omni.physx\|ErrorCode\|\[Warning\]" | head -${1:-200}; }
if [ "${SKIP_TRAIN:-0}" != 1 ]; then
  $R handover_sac.py $A --num_envs ${NE:-256} --iters ${ITERS:-40000} ${EXTRA} 2>&1 | filt 400
fi
$R handover_sac.py $A --num_envs ${NE_EVAL:-512} --eval $OUT/last.pt 2>&1 | filt 40
timeout 1800 $R handover_sac.py $A --eval $OUT/last.pt --video 2>&1 | filt 40
ls -la $OUT

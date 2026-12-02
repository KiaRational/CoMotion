#!/bin/bash
#SBATCH --job-name=isaac_handover
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%A_%a.out
# Isaac Sim transfer test of exported clips (prep_isaac.sh). Array task i runs every NTASK-th clip.
#   NTASK=4 sbatch --array=0-3 CoMotion/sim/isaac_run.sh        [env: CLIPS=name,name  VIDEO=0  OUT=dir]
P=/scratch/kghasemz/PCGML; S=$P/sim_out; OUT=${OUT:-$S/results}; mkdir -p $OUT
cd $P/CoMotion/sim
i=${SLURM_ARRAY_TASK_ID:-0}; n=${NTASK:-1}
mapfile -t ALL < <(grep -o '"name": "[^"]*"' $S/clips.json | cut -d'"' -f4)
[ -n "$CLIPS" ] && IFS=, read -ra ALL <<< "$CLIPS"
V="--video"; [ "${VIDEO:-1}" = 0 ] && V=""
for k in "${!ALL[@]}"; do
  [ $((k % n)) = $i ] || continue; c=${ALL[$k]}
  mesh=$(grep -A2 "\"name\": \"$c\"" $S/clips.json | grep -o '"mesh": "[^"]*"' | cut -d'"' -f4)
  echo "=== $c ($mesh)"; date
  timeout 1200 /scratch/kghasemz/isaaclab/v6/run.sh handover_isaac.py --clip $S/clips/$c.npz --urdf $S/shadow_rh.urdf \
    --mesh $mesh --out $OUT $V 2>&1 | grep -aE "^\[isaac\]|Traceback|Error|error:|File \"/scratch" | grep -v "omni.physx\|ErrorCode" | head -40
done
date

#!/bin/bash
# Stage 8 driver: role-swap every usable H->R episode into an R->H episode (submit from $PCGML_ROOT; light, no Python).
#   1. clip list = GOOD + FIXABLE episodes of the refined-data audit (logs/audit_refined/quality.csv)
#   2. object_model/ = links to the original meshes (+ '<obj>_mirror.obj' written by the jobs for left-hand episodes)
#   3. array job: role_swap.py (dense part-matched contact retargeting), round-robin over NTASK tasks
#   4. summary job: retargeting metrics over all episodes -> $OUT/summary.md
# usage: bash CoMotion/preprocess/08_role_swap/role_swap_all.sh            [env: OUT, NTASK, CONTACT, QUAL]
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
OUT=${OUT:-$P/data/role_swap_v1}; NTASK=${NTASK:-60}; CONTACT=${CONTACT:-dense}; QUAL=${QUAL:-$P/logs/audit_refined/quality.csv}
mkdir -p $OUT/object_model
awk -F, 'NR>1 && ($2=="GOOD" || $2=="FIXABLE") {print $1}' $QUAL > $OUT/clips.txt
for f in $D/object_model/*.obj; do ln -sf $f $OUT/object_model/; done
echo "$(wc -l < $OUT/clips.txt) clips -> $OUT ($NTASK tasks, contact=$CONTACT)"
J=$(sbatch --parsable --array=0-$((NTASK - 1)) --time=4:00:00 \
      --export=ALL,CONTACT=$CONTACT,CLIPS=$OUT/clips.txt,OUTR=$OUT $PP/08_role_swap/role_swap.sh)
S=$(sbatch --parsable --dependency=afterany:$J --export=ALL,ROOTS="role_swap=$OUT",REPORT=$OUT/summary.md \
      $PP/08_role_swap/compare_modes.sh)
echo "role swap array: $J | summary: $S  (rerunning this script skips finished episodes)"

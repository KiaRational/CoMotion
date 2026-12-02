#!/bin/bash
#SBATCH --job-name=viz_guide
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
# Interactive 4D pages for the phase-aware guidance evaluation (64 held-out clips, e_* sample sets):
# one page per window, every model x {plain, projection, guidance, guidance + projection} x direction as tracks.
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
G=$P/DexH2R/GraspAndMotionet; D=$P/DexH2R/dataset; OUT=$P/viz_out/guidance; mkdir -p $OUT
TRACKS=$(python - <<PY
import json
t = []
for run, nm in (("cond12_v3", "DDPM"), ("cond12_fm_v3", "FM")):
    for tag, tn in (("e_base", "plain"), ("e_proj", "+ projection"), ("e_guide", "+ guidance"), ("e_guide_proj", "+ guidance + projection")):
        for d, dn in (("h2r", "H→R"), ("r2h", "R→H")):
            t.append([f"{nm} {tn} ({dn})", f"$P/runs/{run}/{tag}/joint", d])
print(json.dumps(t))
PY
)
GT=$P/runs/cond12_v3/e_base/gt
# one window per subject/object, up to NVIZ
SEQS=$(cd $GT && ls -d */*/*_h2r_0 | awk -F/ '!seen[$1"/"$2]++' | head -${NVIZ:-12})
echo "$SEQS"
cd $G
SAMPLE_TRACKS="$TRACKS" BASE_NAME="recorded window (reference)" python -u $PP/03_visualize/viz4d.py \
  $GT $D/object_model $G/visualize_dataset/mano_model_np $PP/03_visualize/template.html $OUT $SEQS 2>&1 | grep -v -i warn
grep -E "^\|" $P/logs/guide_audit_2610377.out > $OUT/summary.md
ls -la $OUT

#!/bin/bash
#SBATCH --job-name=comotion_viz
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%j.out
# Compare runs side by side: one 4D page per window (all models x modes as selectable tracks) + physics audit.
# usage: RUNS="unet_v0 tf_v0" TAG=samples_50k NVIZ=8 sbatch --export=ALL CoMotion/model/viz_samples.sh
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
RUNS=${RUNS:-"unet_v0 tf_v0"}; TAG=${TAG:-samples_50k}; NVIZ=${NVIZ:-8}
G=$P/DexH2R/GraspAndMotionet; D=$P/DexH2R/dataset; OUT=$P/viz_out/$TAG; mkdir -p $OUT
FIRST=$(echo $RUNS | cut -d' ' -f1)
cd $G

# ---- 1) audit every sample (same metrics as the dataset audit)
for r in $RUNS; do for mode in gt joint indep robot human; do
  R=$P/runs/$r/$TAG/$mode; [ -d $R ] || continue
  [ $mode = gt ] && [ $r != $FIRST ] && continue    # ground truth is identical across runs
  python -u $PP/06_audit/audit.py $R ${OBJ:-$D/object_model} $G/visualize_dataset/mano_model_np \
    $P/runs/$r/$TAG/audit_$mode.jsonl $(ls $R) 2>&1 | grep -v -i -E "warn|torch.load = |done"
done; done

# ---- 2) 4D pages: base = reference window, tracks = every run x mode x direction
TRACKS=$(python - <<PY
import json, os
names = {"joint": "full handover", "indep": "independent baseline", "robot": "robot | human", "human": "human | robot"}
t = []
for r in "$RUNS".split():
    for m in ("joint", "indep", "robot", "human"):
        for d, dn in (("h2r", "H→R"), ("r2h", "R→H")):
            if os.path.isdir(f"$P/runs/{r}/$TAG/{m}"):  # a run may not have every mode (e.g. indep)
                t.append([f"{r}: {names[m]} ({dn})", f"$P/runs/{r}/$TAG/{m}", d])
print(json.dumps(t))
PY
)
SEQS=$(cd $P/runs/$FIRST/$TAG/gt && ls -d */*/*_h2r_0 | head -$NVIZ)
SAMPLE_TRACKS="$TRACKS" BASE_NAME="recorded window (reference)" python -u $PP/03_visualize/viz4d.py \
  $P/runs/$FIRST/$TAG/gt ${OBJ:-$D/object_model} $G/visualize_dataset/mano_model_np $PP/03_visualize/template.html $OUT $SEQS \
  2>&1 | grep -v -i warn

# ---- 3) summary table
python - <<PY
import json, numpy as np
from pathlib import Path
P = Path("$P"); rows = []
def load(f): return [json.loads(l) for l in open(f)] if f.exists() else []
first = "$FIRST"
for r in "$RUNS".split():
    for m in ("gt", "joint", "indep", "robot", "human"):
        recs = load(P / "runs" / (first if m == "gt" else r) / "$TAG" / f"audit_{m}.jsonl")
        if m == "gt" and r != first: continue
        for d in ("h2r", "r2h"):
            x = [z for z in recs if f"_{d}_" in z["seq"]]
            if not x: continue
            g = lambda k: np.array([z.get(k, np.nan) for z in x], float)
            rows.append(["reference" if m == "gt" else r, m, d.upper().replace("2", "→"), len(x),
                         np.nanmedian(g("h_pen_p90_mm")), np.nanmedian(g("r_pen_p90_mm")),
                         np.mean(g("hr_pen_frames_10mm") >= 3) * 100, np.nanmedian(g("h_far_at_grasp_cm")),
                         np.mean(g("float_any") > 0) * 100, np.mean(g("no_release") > 0) * 100,
                         np.nanmedian(g("wrist_vmax")), np.nanmedian(g("palm_vmax"))])
hdr = "| run | mode | dir | n | human pen p90 mm | robot pen p90 mm | human-robot clash % | hand-obj gap at grasp cm | object floats % | no release % | wrist vmax m/s | palm vmax m/s |"
lines = [hdr, "|" + "---|" * 12] + ["| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in row) + " |" for row in rows]
(Path("$OUT") / "summary.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
PY
ls -la $OUT

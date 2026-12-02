#!/bin/bash
#SBATCH --job-name=guide_audit
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%j.out
# Audit the guided samples (same audit as the dataset / samples_final) and print one table next to the old results.
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
G=$P/DexH2R/GraspAndMotionet; D=$P/DexH2R/dataset; SUF=${SUF:-}
cd $G
for RUN in cond12_v3 cond12_fm_v3; do for T in ${TAGS:-samples_guide$SUF samples_guide${SUF}_p4}; do
  for MODE in joint gt; do R=$P/runs/$RUN/$T/$MODE; [ -d $R ] || continue; rm -f $P/runs/$RUN/$T/audit_$MODE.jsonl
  python -u $PP/06_audit/audit.py $R $D/object_model $G/visualize_dataset/mano_model_np $P/runs/$RUN/$T/audit_$MODE.jsonl $(ls $R) \
    2>&1 | grep -v -i -E "warn|torch.load = |done"
  done
done; done
python - <<PY
import json, numpy as np
from pathlib import Path
P = Path("$P"); suf = "$SUF"
def load(f): return [json.loads(l) for l in open(f)] if f.exists() else []
rows = [("recorded", "${GT:-cond12_v3/samples_final_p4/audit_gt.jsonl}")]
for run, nm in (("cond12_v3", "DDPM"), ("cond12_fm_v3", "FM")):
    if not "${NOOLD:-}": rows += [(f"{nm}", f"{run}/samples_final/audit_joint.jsonl"), (f"{nm} + projection", f"{run}/samples_final_p4/audit_joint.jsonl")]
    rows += [(f"{nm} {t}", f"{run}/{t}/audit_joint.jsonl") for t in "${TAGS:-samples_guide$SUF samples_guide${SUF}_p4}".split()]
print("| model | n | human pen p90 mm | robot pen p90 mm | human pen max mm | robot pen max mm | clash % | gap at grasp cm | floats % | wrist vmax |")
print("|---|---|---|---|---|---|---|---|---|---|")
for nm, f in rows:
    x = [z for z in load(P / "runs" / f) if "_h2r_" in z["seq"]]
    if not x: print(f"| {nm} | missing |"); continue
    g = lambda k: np.array([z.get(k, np.nan) for z in x], float)
    print(f"| {nm} | {len(x)} | {np.nanmedian(g('h_pen_p90_mm')):.2f} | {np.nanmedian(g('r_pen_p90_mm')):.2f} | {np.nanmedian(g('h_pen_max_mm')):.2f} | "
          f"{np.nanmedian(g('r_pen_max_mm')):.2f} | {np.mean(g('hr_pen_frames_10mm') >= 3) * 100:.0f} | {np.nanmedian(g('h_far_at_grasp_cm')):.2f} | "
          f"{np.mean(g('float_any') > 0) * 100:.0f} | {np.nanmedian(g('wrist_vmax')):.2f} |")
PY

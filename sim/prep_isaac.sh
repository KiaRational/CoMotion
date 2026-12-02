#!/bin/bash
#SBATCH --job-name=prep_isaac
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x_%j.out
# Pick successful DDPM-hold (+guidance+projection) hand-overs, 6 per direction (distinct objects), and the same windows
# from DDPM (+guidance+projection); export them for the Isaac Sim transfer test.  OUT=<dir> sbatch sim/prep_isaac.sh
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
OUT=${OUT:-$P/sim_out}; N=${NPER:-6}
ARGS=$(python - <<PY
import json
rows = [json.loads(l) for l in open("$P/runs/cond12_v3_hold/ev_gp/eval_joint.jsonl")]
rows = [r for r in rows if r.get("success") and r["seq"].endswith("_0")]
rows.sort(key=lambda r: (r["h_pen_p90"] + r["r_pen_p90"], r.get("r_spin", 0)))
out = []
for d in ("H->R", "R->H"):
    seen = set()
    for r in rows:
        o = r["seq"].split("/")[1].replace("_mirror", "")
        if r["dir"] == d and o not in seen and len([x for x in out if x[1] == d]) < $N:
            seen.add(o); out.append((r["seq"], d))
args = []
for s, d in out:
    n = s.replace("/", "__")
    g = s.rsplit("_", 1)[0] + "_0"
    args += [f"hold__{n}=$P/runs/cond12_v3_hold/ev_gp/joint/{s}", f"ddpm__{n}=$P/runs/cond12_v3/ev_gp/joint/{s}",
             f"rec__{n}=$P/runs/cond12_v3/ev_plain/gt/{g}"]
print(" ".join(args))
PY
)
cd $G && python -u $CM/sim/prep_isaac.py $OUT $P/data/role_swap_v1/object_model $G/visualize_dataset/mano_model_np $ARGS 2>&1 | grep -vi warn
ls $OUT $OUT/clips | head -40

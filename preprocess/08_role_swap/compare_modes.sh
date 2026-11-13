#!/bin/bash
#SBATCH --job-name=role_swap_cmp
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=0:15:00
#SBATCH --output=logs/%x_%j.out
# compare role-swap retargeting modes: usage ROOTS="name=dir ..." sbatch compare_modes.sh
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
python - <<PY
import json, numpy as np
from pathlib import Path
rows = []
for item in "$ROOTS".split():
    name, d = item.split("=")
    R = {"/".join(f.parts[-4:-1]): json.load(open(f)) for f in Path(d).glob("*/*/*/role_swap.json")}
    v = lambda f: np.array([f(r) if f(r) is not None else np.nan for r in R.values()], float)  # noqa: E731
    rows.append([name, len(R),
        np.nanmedian(v(lambda r: r["contact_match"]["robot_giver"]["median_mm"])), np.nanmedian(v(lambda r: r["contact_match"]["robot_giver"]["within_5mm"])) * 100,
        np.nanmedian(v(lambda r: r["contact_match"]["human_receiver"]["median_mm"])), np.nanmedian(v(lambda r: r["contact_match"]["human_receiver"]["within_5mm"])) * 100,
        np.nanmedian(v(lambda r: r["robot_giver"]["pen_p90_mm"])), np.nanmedian(v(lambda r: r["human_receiver"]["pen_p90_mm"])),
        np.nanmedian(v(lambda r: r["robot_giver"]["contact_frac_in_hold"])) * 100, np.nanmedian(v(lambda r: r["human_receiver"]["contact_frac_in_hold"])) * 100,
        np.mean(v(lambda r: r["object_supported_frac"]) >= 0.95) * 100, np.mean(v(lambda r: r["hr_clash_frames_5mm"]) >= 3) * 100,
        np.median(v(lambda r: r["sec"]))])
hdr = ["mode", "clips", "giver contact err median mm", "giver contacts within 5 mm %", "receiver contact err median mm",
       "receiver contacts within 5 mm %", "giver pen p90 mm", "receiver pen p90 mm", "giver in contact while holding %",
       "receiver in contact while holding %", "clips supported >=95% %", "clips with clash %", "sec/clip"]
out = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
out += ["| " + " | ".join(f"{x:.1f}" if isinstance(x, float) else str(x) for x in r) + " |" for r in rows]
print("\n".join(out)); Path("${REPORT:-$P/viz_out/role_swap_compare.md}").write_text("\n".join(out) + "\n")
PY

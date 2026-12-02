#!/bin/bash
#SBATCH --job-name=role_swap_viz
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
# 4D pages: base = recorded (refined) H->R clip, extra track = role-swapped R->H clip; + metrics summary
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
OUTR=${OUTR:-$P/data/role_swap_pilot}; VIZ=${VIZ:-$P/viz_out/role_swap_pilot}; NVIZ=${NVIZ:-12}; mkdir -p $VIZ
python - <<PY
import json, numpy as np
from pathlib import Path
recs = [json.load(open(f)) for f in sorted(Path("$OUTR").glob("*/*/*/role_swap.json"))]
g = lambda a, b: np.array([r[a][b] if r[a][b] is not None else np.nan for r in recs], float)
s = lambda k: np.array([r[k] if r[k] is not None else np.nan for r in recs], float)
lines = [f"clips: {len(recs)}",
 f"robot giver   : pen p90 median {np.nanmedian(g('robot_giver','pen_p90_mm')):.2f} mm (>5 mm: {np.mean(g('robot_giver','pen_p90_mm')>5)*100:.0f}%) | "
 f"contact during its hold {np.nanmedian(g('robot_giver','contact_frac_in_hold')):.2f} | fingertip dist to human tips {np.nanmedian(g('robot_giver','tip_err_vs_human_mm')):.1f} mm",
 f"human receiver: pen p90 median {np.nanmedian(g('human_receiver','pen_p90_mm')):.2f} mm (>5 mm: {np.mean(g('human_receiver','pen_p90_mm')>5)*100:.0f}%) | "
 f"contact during its hold {np.nanmedian(g('human_receiver','contact_frac_in_hold')):.2f} | fingertip dist to robot tips {np.nanmedian(g('human_receiver','tip_err_vs_robot_mm')):.1f} mm",
 f"object supported (some hand within 5 mm, from first touch on): median {np.nanmedian(s('object_supported_frac')):.2f}, clips >= 0.9: {np.mean(s('object_supported_frac')>=0.9)*100:.0f}%",
 f"human-robot clash (<5 mm) frames: median {np.median(s('hr_clash_frames_5mm')):.0f}, clips with >=3: {np.mean(s('hr_clash_frames_5mm')>=3)*100:.0f}%",
 f"knuckle calibration error: {np.median(s('calib_knuckle_mm')):.1f} mm | sec/clip {np.median(s('sec')):.0f}"]
Path("$VIZ/summary.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
for r in sorted(recs, key=lambda r: r["seq"]):
    print(f"{r['seq']:36s} giver pen {r['robot_giver']['pen_p90_mm']:5.1f} contact {r['robot_giver']['contact_frac_in_hold']} | "
          f"recv pen {r['human_receiver']['pen_p90_mm']:5.1f} contact {r['human_receiver']['contact_frac_in_hold']} | "
          f"supported {r['object_supported_frac']:.2f} clash {r['hr_clash_frames_5mm']}")
PY
SEQS=$(cd $OUTR && ls -d */*/* | grep -v _mirror | awk "NR%150==1" | head -$NVIZ)  # mirrored clips have no recorded base clip
cd $G
SAMPLE_TRACKS="[[\"role swap: robot gives -> human receives (R→H)\", \"$OUTR\", \"x\"]]" BASE_NAME="recorded: human gives -> robot (H→R)" \
python -u $PP/03_visualize/viz4d.py $D/DexH2R_refined_v21 $D/object_model $G/visualize_dataset/mano_model_np \
  $PP/03_visualize/template.html $VIZ $SEQS 2>&1 | grep -v -i warn

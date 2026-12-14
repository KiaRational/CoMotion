#!/bin/bash
#SBATCH --job-name=paper_frames --account=aip-mtaylor3 --cpus-per-task=2 --mem=4G --time=0:20:00
#SBATCH --output=/scratch/kghasemz/PCGML/logs/%x_%j.out
# 5 evenly spaced frames per method for a few windows -> report/frames/<window>/<method>_<k>.png
module --force purge; module load StdEnv/2023 ffmpeg/7.1.1
V=/scratch/kghasemz/PCGML/renders/videos; O=/scratch/kghasemz/PCGML/report/frames
declare -A M=([gt]=cond12_v3/ev_plain/gt [indep]=indep_eval/ev_plain/joint [ddpm]=cond12_v3/ev_plain/joint [ours]=cond12_v3_hold/ev_gp/joint [ddpm_gp]=cond12_v3/ev_gp/joint [hold]=cond12_v3_hold/ev_plain/joint)
for w in 21/big_milk/0_h2r_0 3/sprite/0_h2r_0 4/ice_black_tea/1_h2r_0 3/yogurt/0_h2r_0 21/big_milk/0_r2h_0; do
  d=$O/${w//\//_}; mkdir -p $d
  for m in "${!M[@]}"; do
    f=$V/${M[$m]}/$w.mp4; [ -s $f ] || { echo "missing $m $w"; continue; }
    n=$(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 $f)
    for k in 0 1 2 3 4; do
      i=$(( (n - 1) * (2 + 6 * k) / 30 ))   # 0.07 .. 0.87 of the clip
      ffmpeg -y -loglevel error -i $f -vf "select=eq(n\,$i)" -frames:v 1 $d/${m}_$k.png
    done
  done
  echo "done $w"
done

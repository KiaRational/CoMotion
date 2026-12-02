#!/bin/bash
#SBATCH --job-name=viz_final
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
# Interactive 4D pages of the final comparison on the 12 windows of the Isaac Sim test (sim_out/clips.json):
# recorded window (base) + DDPM + guidance + projection + DDPM-hold + guidance + projection (sample 0 of each).
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
G=$P/DexH2R/GraspAndMotionet; OUT=${OUT:-$P/viz_out/final}; mkdir -p $OUT
TRACKS='[["DDPM + guidance + projection", "'$P'/runs/cond12_v3/ev_gp/joint", "h2r"],
         ["DDPM-hold + guidance + projection (ours)", "'$P'/runs/cond12_v3_hold/ev_gp/joint", "h2r"]]'
SEQS=$(grep -o '"name": "hold__[^"]*"' $P/sim_out/clips.json | cut -d'"' -f4 | sed 's/^hold__//; s/__/\//g')
echo "$SEQS"
cd $G
SAMPLE_TRACKS="$TRACKS" BASE_NAME="recorded window (reference)" python -u $PP/03_visualize/viz4d.py \
  $P/runs/cond12_v3/ev_plain/gt $P/data/role_swap_v1/object_model $G/visualize_dataset/mano_model_np $PP/03_visualize/template.html $OUT $SEQS 2>&1 | grep -v -i warn
ls -la $OUT

#!/bin/bash
#SBATCH --job-name=role_swap
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%A_%a.out
# usage: CLIPS=<file with subj/obj/idx lines> OUTR=<out_root> sbatch --array=0-N --export=ALL role_swap.sh
#        (clips split round-robin over array tasks); or: sbatch role_swap.sh subj/obj/idx ...
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
OUTR=${OUTR:-$P/data/role_swap_pilot}; mkdir -p $OUTR
if [ $# -gt 0 ]; then SEQS="$@"
else N=${SLURM_ARRAY_TASK_COUNT:-1}; K=${SLURM_ARRAY_TASK_ID:-0}; SEQS=$(awk -v n=$N -v k=$K '(NR-1)%n==k' $CLIPS); fi
cd $G
python -u $PP/08_role_swap/role_swap.py $D/DexH2R_refined_v21 $D/object_model $G/visualize_dataset/mano_model_np \
  $D/object_sdf_v2 $OUTR $SEQS 2>&1 | grep -v -i -E "warn|torch.load = "

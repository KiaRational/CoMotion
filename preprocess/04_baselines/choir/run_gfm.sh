#!/bin/bash
#SBATCH --job-name=gfm_run
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# usage: sbatch run_gfm.sh subj/obj/seq ...   (CHOIR stage-2 GraspFlowMatching, pretrained)
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/gfm/bin/activate
export PYTHONWARNINGS=ignore
D=$P/DexH2R/dataset
cd $PP/04_baselines/choir
python -u run_gfm.py $D/DexH2R_motion $D/object_model $P/DexH2R/GraspAndMotionet/visualize_dataset/mano_model_np \
  $D/DexH2R_gfm_test "$@"

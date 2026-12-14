#!/bin/bash
#SBATCH --job-name=dx_convert --account=aip-mtaylor3 --gres=gpu:l40s:1 --cpus-per-task=8 --mem=48G --time=2:00:00
#SBATCH --output=/scratch/kghasemz/PCGML/logs/%x_%j.out
# v2d result bundles (export.sbatch) -> FlashCHORD training data with the v2d tool chain (as robot/run_convert.sbatch,
# minus our-reconstruction steps: no bundle export, no round-table writer, no provided collision meshes):
#   ego_recon loader (--no_ground_align: DexH2R world is already z-up) -> rigid URDF -> retarget to Sharpa -> support surface
# Output tree: $V2D_ROOT/robot/hmd_dx (parquets), rg_cache_dx. Usage: sbatch convert.sbatch seq:object ...
set -euo pipefail
source ~/v2d-vulcan/env.sh
HMD=$V2D_ROOT/robot/hmd_dx; RGC=$V2D_ROOT/robot/rg_cache_dx; mkdir -p $HMD $RGC
RG=$V2D_ROOT/fc_src/robotic_grounding; LIB=$V2D_ROOT/fc_src/reconstruction/modules/v2d_task_library_loader/lib
for so in "$@"; do
  SEQ=${so%%:*}; OBJ=${so##*:}; CLIP=$V2D_ROOT/robot/clips/$SEQ
  echo "=== $SEQ ($OBJ)"
  docker run --rm --gpus all -v $V2D_ROOT:$V2D_ROOT -v $HOME/v2d-vulcan:$HOME/v2d-vulcan -e HUMAN_MOTION_DATA_DIR=$HMD \
    -v $LIB:/opt/conda/lib/python3.11/site-packages/v2d/task_library_loader/lib \
    -e ROBOTIC_GROUNDING_INTERMEDIATE_DIR=$RGC -e PYTHONPATH=$RG/source/robotic_grounding -e V2D_ROOT=$V2D_ROOT rg bash -c "
  set -e; cd $RG
  python -m v2d.task_library_loader.lib.run_loader --dataset ego_recon --dataset_root $CLIP --object_name $OBJ \
    --sequence_name $SEQ --no_ground_align --ground_z_offset=0.0 --mano_model_dir $V2D_ROOT/weights/hand --device cuda:0 --save
  python scripts/generate_rigid_urdfs.py --dataset ego_recon
  python scripts/retarget/run_retarget.py --dataset ego_recon --robot sharpa_wave --sequence_pattern '$SEQ' --save
  python scripts/reconstruct_support_surfaces.py --dataset ego_recon --sequence_pattern '$SEQ' || echo 'support surface step failed (continuing)'
  find $HMD -name '*.parquet' | grep -i '$SEQ' | head
  "
done

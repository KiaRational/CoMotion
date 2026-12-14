#!/bin/bash
#SBATCH --job-name=dx_export --account=aip-mtaylor3 --cpus-per-task=2 --mem=8G --time=0:30:00
#SBATCH --output=/scratch/kghasemz/PCGML/logs/%x_%j.out
# DexH2R / CoMotion windows -> v2d result bundles (to_v2d.py). Seqs: recorded (rec) and generated (gen, DDPM-grasp
# + guidance + projection, sample 0) human->robot windows of a watering can, a bottle and a cube.
. /scratch/kghasemz/PCGML/CoMotion/preprocess/config.sh
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
GT=$P/runs/cond12_v3/ev_plain/gt; GEN=$P/runs/cond12_v3_grip_aug/ev_gp/joint
cd $G && python -u $CM/sim/to_v2d.py /scratch/kghasemz/v2d $P/data/role_swap_v1/object_model $G/visualize_dataset/mano_model_np \
  dx_rec_watering=$GT/4/elephant_watering_can/0_h2r_0:elephant_watering_can dx_gen_watering=$GEN/4/elephant_watering_can/0_h2r_0:elephant_watering_can \
  dx_rec_bottle=$GT/3/sprite/0_h2r_0:sprite dx_gen_bottle=$GEN/3/sprite/0_h2r_0:sprite \
  dx_rec_cube=$GT/3/ovaltine_magic_cube/0_h2r_0:ovaltine_magic_cube dx_gen_cube=$GEN/3/ovaltine_magic_cube/0_h2r_0:ovaltine_magic_cube 2>&1 | grep -vi warn

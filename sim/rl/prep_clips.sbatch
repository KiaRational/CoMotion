#!/bin/bash
#SBATCH --job-name=sac_prep --account=aip-mtaylor3 --cpus-per-task=2 --mem=8G --time=0:30:00
#SBATCH --output=/scratch/kghasemz/PCGML/logs/%x_%j.out
# Isaac clips (prep_isaac.py) of the H->R windows used for the handover SAC: watering can / bottle / cube,
# recorded (rec) and generated (gen = DDPM-grasp + guidance + projection, sample 0). Output: sim_out_sac/
. /scratch/kghasemz/PCGML/CoMotion/preprocess/config.sh
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
GT=$P/runs/cond12_v3/ev_plain/gt; GEN=$P/runs/cond12_v3_grip_aug/ev_gp/joint
cd $G && python -u $CM/sim/prep_isaac.py $P/sim_out_sac $P/data/role_swap_v1/object_model $G/visualize_dataset/mano_model_np \
  rec_watering=$GT/4/elephant_watering_can/0_h2r_0 gen_watering=$GEN/4/elephant_watering_can/0_h2r_0 \
  rec_bottle=$GT/3/sprite/0_h2r_0 gen_bottle=$GEN/3/sprite/0_h2r_0 \
  rec_cube=$GT/3/ovaltine_magic_cube/0_h2r_0 gen_cube=$GEN/3/ovaltine_magic_cube/0_h2r_0 2>&1 | grep -vi warn
ls -la $P/sim_out_sac $P/sim_out_sac/clips

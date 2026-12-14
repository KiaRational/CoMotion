# run inside the FlashCHORD image (run_fc.sbatch, FC_SRC=fc_src_rewards): env SEQ, HMD as train_v2d_reward_hmd.sh
P=${HMD}/ego_recon/processed/sequence_id=${SEQ}/robot_name=sharpa_wave
HV=/scratch/kghasemz/v2d/robot/hand_valid/${SEQ}.json; [ -f $HV ] && export V2D_HAND_VALID=$HV
python /scratch/kghasemz/PCGML/CoMotion/sim/v2d/debug_nan.py experiment=sharpa_flash_sac_v2d "task.parquet='${P}'" \
  reset.seed=42 curriculum=tracking_250m_task2 scene.support=false sim.njmax=1024 sim.nconmax=512 scene.world_count=${NW:-256} \
  logging.mode=disabled sim.fps=15.0 task.motion_speed=1.0 output_dir=/scratch/kghasemz/v2d/robot/fc_out/debug_${SEQ} hydra.run.dir=/scratch/kghasemz/v2d/robot/fc_out/debug_${SEQ}/hydra

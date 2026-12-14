#!/bin/bash
#SBATCH --job-name=paper_figs --account=aip-mtaylor3 --cpus-per-task=2 --mem=4G --time=0:10:00
#SBATCH --output=/scratch/kghasemz/PCGML/logs/%x_%j.out
module --force purge; module load StdEnv/2023 python/3.12.4; source $SCRATCH/venvs/dexviz/bin/activate
cd /scratch/kghasemz/PCGML/report && python make_figs.py 21_big_milk_0_h2r_0 3_sprite_0_h2r_0

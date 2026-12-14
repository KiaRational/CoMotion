#!/bin/bash
#SBATCH --job-name=paper_arch2 --account=aip-mtaylor3 --cpus-per-task=2 --mem=4G --time=0:10:00
#SBATCH --output=/scratch/kghasemz/PCGML/logs/%x_%j.out
module --force purge; module load StdEnv/2023 python/3.12.4; source $SCRATCH/venvs/dexviz/bin/activate
cd /scratch/kghasemz/PCGML/pres && python paper_arch2.py

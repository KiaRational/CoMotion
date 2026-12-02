#!/bin/bash
#SBATCH --job-name=check_hold
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:20:00
#SBATCH --output=logs/%x_%j.out
# In-hand spin / slide + resting-object motion for recorded and sampled windows. RUNS="run:name ..." TAGS="e_base e_proj ..."
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
source $SCRATCH/venvs/dexviz/bin/activate
A="recorded=$P/runs/cond12_v3/e_base/gt"
for m in ${RUNS:-cond12_v3:DDPM cond12_fm_v3:FM}; do r=${m%%:*}; n=${m#*:}
  for t in ${TAGS:-e_base e_proj e_guide e_guide_proj}; do d=$P/runs/$r/$t/joint; [ -d $d ] && A="$A $n:$t=$d"; done
done
python -u $CM/model/check_hold.py $A

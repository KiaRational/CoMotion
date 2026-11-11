#!/bin/bash
#SBATCH --job-name=setup_dexviz
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
# Creates $SCRATCH/venvs/dexviz and converts the official MANO v1.2 pickles to plain numpy (no chumpy).
# Needs: MANO_LEFT.pkl / MANO_RIGHT.pkl (register at https://mano.is.tue.mpg.de) in $MANO_DIR.
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
module --force purge; module load StdEnv/2023 python/3.12.4
virtualenv --no-download $SCRATCH/venvs/dexviz && source $SCRATCH/venvs/dexviz/bin/activate
pip install --no-index --upgrade pip
grep -v "^mano @" $PP/00_setup/requirements_dexviz.txt | grep -v "^#" | xargs pip install --no-index
pip install --no-deps "git+https://github.com/otaheri/MANO@5869ab059c1bf31cc724f57eaf93e041135e8960"
MANO_DIR=${MANO_DIR:-$G/visualize_dataset/mano_model}; mkdir -p $G/visualize_dataset/mano_model_np
python $PP/00_setup/mano_nochumpy.py $MANO_DIR $G/visualize_dataset/mano_model_np

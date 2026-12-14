#!/bin/bash
#SBATCH --job-name=dx_phys --account=aip-mtaylor3 --cpus-per-task=2 --mem=8G --time=0:20:00
#SBATCH --output=/scratch/kghasemz/PCGML/logs/%x_%j.out
# robot/hmd_dx -> robot/hmd_dx_phys: object URDFs with a realistic mass (0.15 kg, as the Isaac Sim test) and
# mesh-derived inertia (v2d beat1/phys_assets.py), parquets re-pointed (phys_parquets.py). Usage: sbatch phys.sbatch <seq> ...
set -euo pipefail
module load python/3.11.5 arrow/24.0.0
source /scratch/kghasemz/v2d/venv-kaggle/bin/activate
export HMD_SRC=/scratch/kghasemz/v2d/robot/hmd_dx HMD_DST=/scratch/kghasemz/v2d/robot/hmd_dx_phys INERTIA_MIN=1e-4
python /scratch/kghasemz/v2d/beat1/phys_assets.py elephant_watering_can=0.15 sprite=0.15 ovaltine_magic_cube=0.15
python /scratch/kghasemz/v2d/beat1/phys_parquets.py "$@"
grep -h -A3 "<inertial>" $HMD_DST/ego_recon/processed/*_rigid.urdf | grep -E "mass" || true

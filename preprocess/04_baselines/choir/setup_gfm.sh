#!/bin/bash
#SBATCH --job-name=gfm_setup
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=0:45:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# Env + checkpoint for CHOIR stage 2 (GraspFlowMatching). Matches the working dexviz stack (torch 2.4.1, pytorch3d 0.7.8).
set -e
module --force purge; module load StdEnv/2023 python/3.12.4
V=$SCRATCH/venvs/gfm; C=$P/third_party/CHOIR
[ -d $V ] || virtualenv --no-download $V
source $V/bin/activate
pip install --no-index --upgrade pip
pip install --no-index torch==2.4.1 torchvision==0.19.1 pytorch3d==0.7.8 timm torchdiffeq trimesh scipy "numpy<2.6" rtree requests lxml
pip uninstall -y mano 2>/dev/null; pip install --no-deps "git+https://github.com/otaheri/MANO@5869ab059c1bf31cc724f57eaf93e041135e8960"
pip install --no-deps chumpy 2>/dev/null || true   # not needed: we load numpy-converted MANO pickles
# release weights: extract only the GraspFlowMatching checkpoint from the 736 MB bundle
CK=$C/stage2_grasp_correction/GraspFlowMatching/results/050-Linear-velocity-None/checkpoints/0040000.pt
if [ ! -s $CK ]; then
  mkdir -p $C/_dl && cd $C/_dl
  curl -sSL -o assets.zip https://github.com/hxwork/CHOIR/releases/download/demo-data-v1/choir_release_assets.zip
  unzip -l assets.zip | grep -i "0040000.pt\|GraspFlowMatching"
  unzip -o -j assets.zip "*GraspFlowMatching/results/050-Linear-velocity-None/checkpoints/0040000.pt" -d . 
  mkdir -p $(dirname $CK) && mv 0040000.pt $CK && cd $C && rm -rf $C/_dl
fi
ls -la $CK
python - <<PY
import sys, torch
sys.path.insert(0, "$C/stage2_grasp_correction/GraspFlowMatching")
from model.model import GraspDepthMagSiT
from transport import Sampler, create_transport
m = GraspDepthMagSiT(); sd = torch.load("$CK", map_location="cpu", weights_only=False)
print("ckpt keys:", list(sd.keys()))
sd = sd.get("ema", sd.get("model")); sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
print("load:", m.load_state_dict(sd)); print("params (M):", sum(p.numel() for p in m.parameters()) / 1e6)
import mano, pytorch3d, timm, torchdiffeq; print("imports ok", torch.__version__, timm.__version__)
PY

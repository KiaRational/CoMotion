#!/bin/bash
#SBATCH --job-name=geneoh_setup
#SBATCH --account=aip-mtaylor3
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=0:45:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# Build the GeneOH-Diffusion env (py3.10 + torch 2.2.0, as tested upstream) and fetch pretrained checkpoints.
set -e
module --force purge; module load StdEnv/2023 gcc/12.3 cuda/12.2 python/3.11.5 opencv/4.11.0
R=$P/third_party/GeneOH-Diffusion; V=$SCRATCH/venvs/geneoh
[ -d $V ] || virtualenv --no-download $V
source $V/bin/activate
pip install --no-index --upgrade pip
pip install --no-index torch==2.4.1 "torch_cluster==1.6.3+torch24.computecanada" "numpy<2" scipy trimesh blobfile psutil scikit-learn \
    tensorboard tensorboardX tqdm ftfy regex "setuptools<81" "torchvision==0.19.1"
pip install openai-clip --no-deps || echo "WARN: openai-clip install failed"
pip install --no-deps -e $R/manopth
SP=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
# numpy>=1.24 removed np.float/np.int/...; the repo still uses them in a few places
cat > $SP/geneoh_np_compat.py <<'PY'
import warnings as _w, numpy as _np
with _w.catch_warnings():
    _w.simplefilter("ignore")
    for _n, _t in (("float", float), ("int", int), ("bool", bool), ("long", int), ("object", object), ("complex", complex)):
        if not hasattr(_np, _n):
            setattr(_np, _n, _t)
PY
echo "import geneoh_np_compat" > $SP/geneoh_np_compat.pth
# MANO models (numpy-converted pickles; see patched ready_arguments)
M=$R/manopth/mano/models
if [ ! -f $M/MANO_LEFT.pkl ] || [ ! -f $M/MANO_LEFT.pkl.orig ]; then
  for s in LEFT RIGHT; do [ -f $M/MANO_$s.pkl.orig ] || mv $M/MANO_$s.pkl $M/MANO_$s.pkl.orig; done
  mkdir -p $M/orig_tmp && for s in LEFT RIGHT; do ln -sf ../MANO_$s.pkl.orig $M/orig_tmp/MANO_$s.pkl; done
  (cd $P/scripts && python dexviz/mano_nochumpy.py $M/orig_tmp $M) && rm -r $M/orig_tmp
fi
# pretrained checkpoints
mkdir -p $R/ckpts
for pair in model.pt:1Zm-xO3-Xbecc-s9euYBCmECIa4eDlSNA model_spatial.pt:1Uv030DkxRE8VgjlMnXhwmAk27L9dNM18; do
  f=${pair%%:*}; id=${pair#*:}
  [ -s $R/ckpts/$f ] || curl -sSL -o $R/ckpts/$f "https://drive.usercontent.google.com/download?id=$id&export=download&confirm=t"
  file $R/ckpts/$f; ls -la $R/ckpts/$f
done
python - <<PY
import numpy as np, torch, torch_cluster, clip, cv2
print("numpy", np.__version__, "np.float ok:", np.float is float, "| torch", torch.__version__, "| torch_cluster ok | clip ok")
import sys; sys.path.insert(0, "$P/third_party/GeneOH-Diffusion/manopth")
from manopth.manolayer import ManoLayer
for side in ("left", "right"):
    m = ManoLayer(mano_root="$P/third_party/GeneOH-Diffusion/manopth/mano/models", side=side,
                  use_pca=False, ncomps=45, flat_hand_mean=True)
    v, j = m(torch.zeros(2, 48), torch.zeros(2, 10), torch.zeros(2, 3))
    print(side, "MANO ok", tuple(v.shape), tuple(j.shape))
ck = torch.load("$P/third_party/GeneOH-Diffusion/ckpts/model_spatial.pt", map_location="cpu")
print("ckpt keys:", list(ck.keys())[:5] if isinstance(ck, dict) else type(ck), "n tensors", len(ck))
PY

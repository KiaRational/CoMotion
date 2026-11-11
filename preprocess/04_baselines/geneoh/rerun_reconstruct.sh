#!/bin/bash
#SBATCH --job-name=geneoh_recon
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# Re-run only GeneOH's reconstruction (predictions reused) with the frame-hold param "smoothing" disabled.
# usage: sbatch rerun_reconstruct.sh <tag> ...
module --force purge; module load StdEnv/2023 gcc/12.3 cuda/12.2 python/3.11.5 opencv/4.11.0
source $SCRATCH/venvs/geneoh/bin/activate
export PYTHONWARNINGS=ignore GENEOH_SEEDS=0 GENEOH_PARAM_SMOOTH=0
SP=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
echo "$PYTHONPATH" | tr ':' '\n' | grep -v '^$' > $SP/cvmfs_module_paths.pth
IO=$P/geneoh_io
cd $P/third_party/GeneOH-Diffusion
for tag in "$@"; do
  out=$IO/output/$tag
  for f in $out/optimized_infos_sv_dict_seed_0_*.npy; do [ -f "$f" ] && mv "$f" "$out/frozen_$(basename $f)"; done
  echo "===== $tag $(date +%T)"
  bash $out/reconstruct.sh > $out/reconstruct_nosmooth.log 2>&1; echo "reconstruct exit $? $(date +%T)"
  grep -E "Error|Traceback" $out/reconstruct_nosmooth.log | head -2; ls $out | grep -c "^optimized_infos_sv_dict_seed_0_"
done

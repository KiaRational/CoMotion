#!/bin/bash
#SBATCH --job-name=geneoh_seqs
#SBATCH --account=aip-mtaylor3
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:30:00
#SBATCH --output=logs/%x_%j.out
. "${COMOTION:-/scratch/kghasemz/PCGML/CoMotion}/preprocess/config.sh"
# usage: sbatch run_geneoh_seqs.sh <tag> ...   (tags from geneoh_io/input/manifest.json)
# Runs GeneOH-Diffusion (pretrained spatial model, TACO real-noise settings, seed 0) on our sequences.
module --force purge; module load StdEnv/2023 gcc/12.3 cuda/12.2 python/3.11.5 opencv/4.11.0
source $SCRATCH/venvs/geneoh/bin/activate
export PYTHONWARNINGS=ignore GENEOH_SEEDS=${GENEOH_SEEDS:-0}
SP=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
echo "$PYTHONPATH" | tr ':' '\n' | grep -v '^$' > $SP/cvmfs_module_paths.pth
IO=$P/geneoh_io
R=$P/third_party/GeneOH-Diffusion
cd $R
EX_P=scripts/val_examples/predict_taco_rndseed_spatial_20231104_017.sh
for tag in "$@"; do
  side=$(python -c "import json; print({m['tag']: m['side'] for m in json.load(open('$IO/input/manifest.json'))}['$tag'])")
  left=$([ "$side" = left ] && echo '--use_left' || echo '')
  out=$IO/output/$tag; mkdir -p $out
  P=$out/predict.sh
  sed -e "s#^export single_seq_path=.*#export single_seq_path=$IO/input/$tag.pkl#" \
      -e "s#^export test_tag=.*#export test_tag=\"${tag}_\"#" \
      -e "s#^export save_dir=.*#export save_dir=$out#" \
      -e "s#^export use_left=.*#export use_left=\"$left\"#" \
      -e "s#python -m sample.predict_taco #python -m sample.predict_taco_pcgml #" $EX_P > $P
  cat > $out/reconstruct.sh <<EOR
export PYTHONPATH=.
CUDA_VISIBLE_DEVICES=0 GENEOH_USE_LEFT=$([ "$side" = left ] && echo 1 || echo 0) python -m sample.reconstruct_data_taco_pcgml --save_dir=$out --test_tag=${tag}_ --single_seq_path=$IO/input/$tag.pkl
EOR
  echo "===== $tag ($side)  $(date +%T)"
  bash $P > $out/predict.log 2>&1; echo "predict exit $? $(date +%T)"; grep -E "Error|Traceback" $out/predict.log | head -3
  bash $out/reconstruct.sh > $out/reconstruct.log 2>&1; echo "reconstruct exit $? $(date +%T)"; grep -E "Error|Traceback|saved to" $out/reconstruct.log | head -3
done

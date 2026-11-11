# Shared paths for every job script in preprocess/. Override by exporting before sbatch, e.g.
#   export PCGML_ROOT=/scratch/$USER/PCGML
# PCGML_ROOT holds the (large, not versioned) data, third-party code and logs; COMOTION is this repository.
export PCGML_ROOT=${PCGML_ROOT:-/scratch/kghasemz/PCGML}
export COMOTION=${COMOTION:-$PCGML_ROOT/CoMotion}
P=$PCGML_ROOT; CM=$COMOTION; PP=$CM/preprocess
D=$P/DexH2R/dataset            # DexH2R data (motion, object_model, refined tracks, split)
G=$P/DexH2R/GraspAndMotionet   # official DexH2R code (Shadow hand model, MANO assets)
mkdir -p $P/logs

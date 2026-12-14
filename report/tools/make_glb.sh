#!/bin/bash
#SBATCH --job-name=glb --account=aip-mtaylor3 --cpus-per-task=4 --mem=16G --time=0:30:00
#SBATCH --output=/scratch/kghasemz/PCGML/logs/%x_%j.out
# usage: sbatch make_glb.sh <npz> <out.glb>
cd /scratch/kghasemz/PCGML
module --force purge; module load StdEnv/2023 blender/4.2.8
blender -b --factory-startup -P scripts/dexviz/blender_glb.py -- "$1" "$2" "${@:3}" 2>&1 | grep -v '^Fra\|^$' | tail -30
ls -la "$2"

#!/bin/bash
#SBATCH --job-name=paper_tex --account=aip-mtaylor3 --cpus-per-task=1 --mem=2G --time=0:10:00
#SBATCH --output=/scratch/kghasemz/PCGML/logs/%x_%j.out
cd /scratch/kghasemz/PCGML/report
pdflatex -interaction=nonstopmode main.tex > build.log 2>&1; bibtex main >> build.log 2>&1
pdflatex -interaction=nonstopmode main.tex >> build.log 2>&1; pdflatex -interaction=nonstopmode main.tex >> build.log 2>&1
grep -E "^!|Warning.*(undefined|Citation)|Overfull" build.log | sort | uniq -c | head -30
pdfinfo main.pdf | grep Pages
mkdir -p preview; rm -f preview/*; pdftoppm -r 70 -png main.pdf preview/p

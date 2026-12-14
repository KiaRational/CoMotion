#!/bin/bash
# LaTeX tables -> PNG (300 dpi, trimmed). Run from this folder: bash render.sh
set -e
cd /scratch/kghasemz/PCGML/CoMotion/results/tables/png; W=$(mktemp -d)
n=0; for t in coordination realism diversity; do n=$((n+1))
  cat > $W/$t.tex <<TEX
\documentclass[11pt]{article}
\usepackage[paperwidth=30cm,paperheight=20cm,margin=1cm]{geometry}
\usepackage{booktabs}
\usepackage{caption}
\captionsetup{width=0.95\linewidth,font=small}
\pagestyle{empty}
\makeatletter
\renewenvironment{table*}[1][]{\def\@captype{table}\begin{minipage}{\linewidth}\centering}{\end{minipage}}
\makeatother
\begin{document}\setcounter{table}{$((n-1))}
\input{$PWD/../table_$t.tex}
\end{document}
TEX
  (cd $W && pdflatex -interaction=nonstopmode -halt-on-error $t.tex >/dev/null) || { tail -30 $W/$t.log; exit 1; }
  pdftoppm -r 300 -png -singlefile $W/$t.pdf $W/$t
  convert $W/$t.png -trim +repage -bordercolor white -border 40 table_$t.png
  echo "ok table_$t.png $(identify -format '%wx%h' table_$t.png)"
done
rm -rf $W

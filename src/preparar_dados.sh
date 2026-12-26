#!/bin/zsh
# Gera os puzzles de treino e de teste (uns 3 minutos). Uso: src/preparar_dados.sh
set -e
cd "$(dirname "$0")/.."; mkdir -p dados
i=0; for par in "5 60000" "6 200000" "7 300000" "8 500000" "9 200000" "10 60000"; do
  i=$((i+1)); node src/gerar_puzzles.js ${=par} $i dados/treino_${par%% *}.bin; node src/gerar_puzzles.js ${par%% *} 1000 9${par%% *} dados/teste_${par%% *}.bin
done

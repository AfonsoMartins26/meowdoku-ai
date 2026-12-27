#!/bin/zsh
# Põe a lógica nova na app já instalada, sem a reconstruir (as permissões mantêm-se).
set -e
cd "$(dirname "$0")/.."
D="$HOME/Library/Application Support/Meowdoku IA/web"; mkdir -p "$D"
cp app/{painel.html,aprender.js,navegar.js,versao.txt} pagina/{jogo,rede,ler,cerebro,botoes}.js "$D/"
echo "atualizado"

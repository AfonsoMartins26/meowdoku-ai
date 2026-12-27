#!/bin/zsh
# Builds "Meowdoku AI.app": the Swift app, the Python networks and a small Python to run them,
# so whoever uses the app does not have to install anything. Needs Xcode and uv (https://docs.astral.sh/uv).
set -e
setopt null_glob
cd "$(dirname "$0")"
version=3.13
swift build -c release --product MeowdokuAI
swift build -c release --product puzzle-generator

# a self-contained Python with only what the networks need (kept between builds)
ready=.build/python runtime=.build/python-unfinished
if [ ! -x $ready/bin/python3 ]; then
  echo "Preparing Python $version…"
  rm -rf $ready $runtime
  uv python install $version
  cp -R "$(dirname "$(dirname "$(readlink -f "$(uv python find --managed-python $version)")")")" $runtime
  uv pip install --quiet --python-version $version --target $runtime/lib/python$version/site-packages mlx numpy
  (cd $runtime && rm -rf include share lib/tcl* lib/tk* lib/itcl* lib/thread* lib/pkgconfig lib/libtcl* lib/libtk* bin/{idle,pip,pydoc,2to3}* bin/python*-config)
  (cd $runtime/lib/python$version && rm -rf test idlelib tkinter turtledemo ensurepip lib2to3 config-* lib-dynload/_tkinter* EXTERNALLY-MANAGED site-packages/{pip,bin,share}* site-packages/numpy/**/tests site-packages/mlx/{include,share,cmake,lib/cmake})
  find $runtime -name __pycache__ -type d -prune -exec rm -rf {} +
  mv $runtime $ready
fi

app="Meowdoku AI.app"
resources="$app/Contents/Resources"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$resources/neural_network" "$resources/models"
cp .build/release/MeowdokuAI "$app/Contents/MacOS/"
cp Resources/Info.plist "$app/Contents/"
cp .build/release/puzzle-generator "$resources/"
cp ../neural_network/*.py "$resources/neural_network/"
cp ../models/*.safetensors "$resources/models/"
cp -R $ready "$resources/python"
iconset="$(mktemp -d)/AppIcon.iconset"
mkdir "$iconset"
swift Resources/make_icon.swift Resources/icon.svg "$iconset"
iconutil -c icns "$iconset" -o "$resources/AppIcon.icns"
codesign --force --sign - "$app"
echo "Built app/$app ($(du -sh "$app" | cut -f1))"

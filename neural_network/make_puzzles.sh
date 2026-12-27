#!/bin/zsh
# Writes the training puzzles (5x5 to 16x16) and the test puzzles (up to 20x20) to data/.
# 18x18 and bigger are only for testing: the network never trains on them.
set -e
cd "$(dirname "$0")/.."
swift build -c release --package-path app --product puzzle-generator
generate=app/.build/release/puzzle-generator
mkdir -p data
puzzles() { [ -s data/$4 ] || $generate $1 $2 $3 data/$4; }  # keeps what is already there

for size in 5 6 7 8 9 10 11 12 13 14 15 16; do puzzles $size $((size < 15 ? 1000 : 500)) 9$size test_$size.bin; done
seed=20
for pair in "5 60000" "6 150000" "7 200000" "8 200000" "9 200000" "10 200000" "11 150000" "12 120000" "13 80000" "14 60000" "15 15000" "16 10000"; do
  seed=$((seed + 1)); puzzles ${=pair} $seed train_${pair%% *}.bin
done
for pair in "18 200" "20 100"; do puzzles ${=pair} 9${pair%% *} test_${pair%% *}.bin; done

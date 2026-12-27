"""Tests a trained network on boards of every size, including sizes it never trained on.

    python neural_network/evaluate.py models/board_network.safetensors
"""
import argparse
import json
import re
from pathlib import Path

from game import evaluate, read_puzzles, scorer
from network import count_weights, load

p = argparse.ArgumentParser()
p.add_argument("network")
p.add_argument("--data", default="data")
p.add_argument("--limit", type=int, default=1000)
p.add_argument("--trained-up-to", type=int, default=16, help="biggest board used in training")
p.add_argument("--json", help="also write the results to this file")
a = p.parse_args()

network, games = load(a.network)
scores = scorer(network)
print(f"{count_weights(network)} weights, trained on {games} games\n\n size   puzzles      won   no mistakes")
rows = []
for size, path in sorted((int(re.search(r"\d+", f.stem)[0]), f) for f in Path(a.data).glob("test_*.bin")):
    test = read_puzzles(path, size)
    r = evaluate(scores, {size: test}, a.limit)[size]
    print(f"{size:>2}x{size:<2} {min(a.limit, len(test[0])):>9} {r['won'] * 100:>7.1f}% {r['perfect'] * 100:>12.1f}%", flush=True)
    rows.append(dict(size=size, puzzles=min(a.limit, len(test[0])), trained=size <= a.trained_up_to, won=r["won"], perfect=r["perfect"]))

if a.json:
    file = Path(a.json)
    results = json.loads(file.read_text()) if file.exists() else {}
    file.write_text(json.dumps({**results, "sizes": rows}, indent=1))

"""Does the network learn more from its own mistakes than from ordinary puzzles?

Collects hard puzzles that the network does not solve at the first try. Two copies of it study for
the same time: one studies a few of those mistakes, the other the same number of ordinary puzzles.
Then both try the hard puzzles that neither of them has seen.

    python docs/measure_mistakes.py        # writes the result to docs/results.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "neural_network")
from game import play, scorer
from learner import Learner, PuzzleMaker
from network import load

STUDIED, STEPS = 14, 15
MODEL, maker = "models/board_network.safetensors", PuzzleMaker("app/.build/release/puzzle-generator")


def right_first_try(network, puzzles):
    """Which puzzles does it solve without a single mistake?"""
    scores, right = scorer(network), []
    for size in sorted({p[0] for p in puzzles}):
        group = [p for p in puzzles if p[0] == size]
        _, _, mistakes, _ = play(scores, np.stack([p[1] for p in group]), np.stack([p[2] for p in group]), size, max_mistakes=1)
        right += [p for p, m in zip(group, mistakes) if m == 0]
    return right


network, _ = load(MODEL)
hard = []
for size in (12, 13, 14):
    puzzles = [(size, r, c) for r, c in zip(*maker.make(size, 1500, 4242 + size))]
    solved = {id(p) for p in right_first_try(network, puzzles)}
    hard += [p for p in puzzles if id(p) not in solved]
order = np.random.default_rng(0).permutation(len(hard))
hard = [hard[i] for i in order]
to_study, unseen = hard[:STUDIED], hard[STUDIED:][:200]
ordinary = [(p[0], r, c) for p, (r, c) in zip(to_study, (tuple(x[0] for x in maker.make(p[0], 1, 999 + i)) for i, p in enumerate(to_study)))]
print(f"{len(hard)} hard puzzles found, {len(unseen)} kept for the test")

result = dict(studied=STUDIED, total=len(unseen), before=len(right_first_try(network, unseen)))
for name, lessons in (("ordinary", ordinary), ("mistakes", to_study)):
    network, _ = load(MODEL)
    learner = Learner(network, network.parameters(), maker, seed=1)
    for size, regions, cats in lessons:
        learner.study(size, regions, cats, steps=STEPS)
    result[name] = len(right_first_try(network, unseen))
    print(name, result[name], "of", len(unseen), flush=True)

file = Path("docs/results.json")
file.write_text(json.dumps({**(json.loads(file.read_text()) if file.exists() else {}), "mistakes": result}, indent=1))

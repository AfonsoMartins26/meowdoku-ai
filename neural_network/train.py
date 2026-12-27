"""Trains the network to play Meowdoku with nothing but its own experience.

It plays, the game answers right or wrong to every try, and it keeps trying until the puzzle is
solved. By then it knows where the cats were, because it found them, and it learns from that game.
The solution is never handed over: the puzzle files are only used to answer right or wrong.

    python neural_network/train.py --games 1000000
"""
import argparse
import json
import math
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from game import evaluate, load_puzzles, play, read_puzzles, scorer, symmetries
from network import CAT, FREE, WRONG, BoardNetwork, count_weights, save


class Memory:
    """The last games played on boards of one size."""

    def __init__(self, size, capacity):
        cells = size * size
        self.capacity, self.next, self.count = capacity, 0, 0
        self.regions, self.cats = (np.zeros((capacity, cells), np.uint8) for _ in range(2))
        self.turn_of, self.turns = np.zeros((capacity, cells), np.uint16), np.zeros(capacity, int)
        self.symmetries = symmetries(size)

    def add(self, regions, cats, turn_of, turns):
        i = (self.next + np.arange(len(regions))) % self.capacity
        self.regions[i], self.cats[i], self.turn_of[i], self.turns[i] = regions, cats, turn_of, turns
        self.next = (self.next + len(regions)) % self.capacity
        self.count = min(self.count + len(regions), self.capacity)

    def sample(self, batch, random):
        """Random moments of random games, each one seen from a random angle."""
        i = random.integers(self.count, size=batch)
        moment = (random.random(batch) * self.turns[i]).astype(int)
        way, game = self.symmetries[random.integers(8, size=batch)], i[:, None]
        regions, cats, turn_of = self.regions[game, way], self.cats[game, way], self.turn_of[game, way]
        state = np.where(turn_of < moment[:, None], np.where(cats == 1, CAT, WRONG), FREE).astype(np.uint8)
        return regions, state, cats


def loss(network, regions, state, cats, size):
    """How wrong the network is about the cells that are still free."""
    scores, free = network(regions, state, size), (state == FREE).astype(mx.float32)
    return (nn.losses.binary_cross_entropy(scores, cats.astype(mx.float32), reduction="none") * free).sum() / free.sum()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--games", type=int, default=1_000_000)
    p.add_argument("--sizes", type=int, nargs="+", default=list(range(5, 15)))
    p.add_argument("--test-sizes", type=int, nargs="*", default=[15, 16, 18, 20], help="sizes it is tested on but never trains on")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--learning-rate", type=float, default=2e-3)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--games-per-round", type=int, default=512)
    p.add_argument("--steps-per-round", type=int, default=8)
    p.add_argument("--curiosity", type=float, default=0.5)
    p.add_argument("--memory", type=int, default=100_000)
    p.add_argument("--snapshots", type=int, nargs="*", default=[], help="also keep the network after this many games")
    p.add_argument("--evaluations", type=int, default=14)
    p.add_argument("--data", default="data")
    p.add_argument("--output", default="runs/latest")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    random = np.random.default_rng(a.seed)
    mx.random.seed(a.seed)

    puzzles, tests = {}, {}
    for size in a.sizes:
        puzzles[size], tests[size] = load_puzzles(a.data, size)
    for size in a.test_sizes:
        tests[size] = read_puzzles(f"{a.data}/test_{size}.bin", size)

    network = BoardNetwork(a.hidden, a.blocks)
    mx.eval(network.parameters())
    print(f"{count_weights(network)} weights", flush=True)
    scores = scorer(network)
    memory = {size: Memory(size, a.memory if size <= 10 else a.memory // 3) for size in a.sizes}

    total_steps = a.games // a.games_per_round * a.steps_per_round
    optimizer = optim.AdamW(learning_rate=a.learning_rate, weight_decay=1e-4)

    def learning_rate(step):  # warm up, then slow down little by little
        return a.learning_rate * min(1, (step + 1) / 200) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(1, step / total_steps))))

    learn = {}

    def learn_from(size, regions, state, cats):
        if size not in learn:
            @partial(mx.compile, inputs=[network.state, optimizer.state], outputs=[network.state, optimizer.state])
            def step(regions, state, cats):
                value, gradient = nn.value_and_grad(network, loss)(network, regions, state, cats, size)
                gradient, _ = optim.clip_grad_norm(gradient, 1.0)
                optimizer.update(network, gradient)
                return value
            learn[size] = step
        return learn[size](mx.array(regions), mx.array(state), mx.array(cats))

    history, games, step, start, last_loss = [], 0, 0, time.time(), 0.0
    snapshots = sorted(a.snapshots)
    milestones = sorted({0, *snapshots, *(int(x) for x in np.geomspace(1000, a.games, a.evaluations))})
    while True:
        while snapshots and games >= snapshots[0]:
            save(network, output / f"snapshot_{snapshots.pop(0)}.safetensors", a.hidden, a.blocks, games)
        if milestones and (games >= milestones[0] or games >= a.games):
            milestones = [m for m in milestones if m > games]
            results = evaluate(scores, tests, 1000 if games >= a.games else 300)
            history.append(dict(games=games, seconds=round(time.time() - start, 1), loss=last_loss, results=results))
            (output / "history.json").write_text(json.dumps(history))
            print(f"{games:>9} games {time.time() - start:6.0f}s loss {last_loss:.4f} | " + " ".join(f"{n}:{r['won'] * 100:.0f}/{r['perfect'] * 100:.0f}" for n, r in results.items()), flush=True)
        if games >= a.games:
            break

        # start with small boards and bring in the bigger ones during the first quarter
        ready = a.sizes[: max(3, math.ceil(len(a.sizes) * min(1, 4 * games / a.games)))]
        size = ready[(games // a.games_per_round) % len(ready)]
        regions, cats = puzzles[size]

        # 1. play
        pick = random.integers(len(regions), size=a.games_per_round)
        turn_of, turns, _, _ = play(scores, regions[pick], cats[pick], size, a.curiosity, random)
        memory[size].add(regions[pick], cats[pick], turn_of, turns)
        games += a.games_per_round

        # 2. learn from what it played
        for _ in range(a.steps_per_round):
            optimizer.learning_rate = learning_rate(step)
            step += 1
            value = learn_from(size, *memory[size].sample(a.batch if size <= 10 else a.batch // 2, random))
            mx.eval(network.state, optimizer.state)
        last_loss = float(value)

    save(network, output / "final.safetensors", a.hidden, a.blocks, games)


if __name__ == "__main__":
    main()

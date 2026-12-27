"""The game as the network experiences it: it tries a cell and only hears "right" or "wrong"."""
import math

import mlx.core as mx
import numpy as np

from network import CAT, WRONG

LIVES = 3
NEVER = 65535  # marks the cells that were not tried


def read_puzzles(path, size):
    """Returns the regions and the cat cells (1 = cat) of every puzzle in a file."""
    data = np.fromfile(path, dtype=np.uint8).reshape(-1, size * size + size)
    regions = data[:, : size * size].copy()
    cats = np.zeros_like(regions)
    cats[np.arange(len(data))[:, None], np.arange(size) * size + data[:, size * size:]] = 1
    return regions, cats


def symmetries(size):
    """The 8 ways to rotate and mirror a board, as orders of its cells."""
    board = np.arange(size * size).reshape(size, size)
    turned = [np.rot90(board, k) for k in range(4)]
    return np.stack([way.reshape(-1) for t in turned for way in (t, t[:, ::-1])])


def fingerprints(regions, size):
    """A key that is equal for puzzles that are the same up to rotation, mirroring and colours."""
    shapes = []
    for way in symmetries(size):
        r = regions[:, way].astype(np.int64)
        first = np.stack([np.argmax(r == g, axis=1) for g in range(size)], 1)
        shapes.append(np.take_along_axis(np.argsort(np.argsort(first, 1), 1), r, 1).astype(np.uint8))
    return [min(shape[i].tobytes() for shape in shapes) for i in range(len(regions))]


def load_puzzles(folder, size):
    """Training and test puzzles. No test puzzle may be in the training set, not even rotated."""
    regions, cats = read_puzzles(f"{folder}/train_{size}.bin", size)
    test = read_puzzles(f"{folder}/test_{size}.bin", size)
    if size <= 9:  # bigger boards have far too many possibilities to repeat by chance
        seen = set(fingerprints(test[0], size))
        keep = np.array([key not in seen for key in fingerprints(regions, size)])
        regions, cats = regions[keep], cats[keep]
    return (regions, cats), test


def scorer(network, batch=1024):
    """Wraps the network in a function from numpy boards to numpy scores."""
    compiled = {}

    def scores(regions, state, size):
        if size not in compiled:
            compiled[size] = mx.compile(lambda r, s: network(r, s, size), inputs=network.state)
        out = []
        for i in range(0, len(regions), batch):
            r, s = regions[i:i + batch], state[i:i + batch]
            count = len(r)
            full = next(x for x in (64, 512, batch) if x >= count)  # few different shapes, so it compiles few times
            if count < full:
                r = np.concatenate([r, np.zeros((full - count, r.shape[1]), np.uint8) + np.arange(r.shape[1], dtype=np.uint8) % size])
                s = np.concatenate([s, np.zeros((full - count, s.shape[1]), np.uint8)])
            out.append(np.array(compiled[size](mx.array(r), mx.array(s)))[:count])
        return np.concatenate(out)

    return scores


def play(scores, regions, cats, size, curiosity=0.0, random=None, max_mistakes=None):
    """Plays every puzzle to the end, or until `max_mistakes`.

    With curiosity 0 it always tries its best cell; above 0 it sometimes tries others.
    Returns the turn in which each cell was tried, the number of turns, the mistakes, and
    how many tries broke a rule that was already visible on the board.
    """
    boards, count = regions.shape
    turn_of = np.full((boards, count), NEVER, np.uint16)
    state = np.zeros((boards, count), np.uint8)
    turns, mistakes, illegal = (np.zeros(boards, int) for _ in range(3))
    row, column = np.divmod(np.arange(count), size)
    reaches = (row[:, None] == row) | (column[:, None] == column) | ((abs(row[:, None] - row) <= 1) & (abs(column[:, None] - column) <= 1))
    playing, turn = np.arange(boards), 0
    while len(playing):
        score = scores(regions[playing], state[playing], size)
        if curiosity > 0:
            score = score / curiosity + random.gumbel(size=score.shape)
        choice = np.where(state[playing] > 0, -1e9, score).argmax(1)
        right = cats[playing, choice] == 1
        clash = (state[playing] == CAT) & (reaches[choice] | (regions[playing] == regions[playing, choice][:, None]))
        illegal[playing] += clash.any(1)
        state[playing, choice] = np.where(right, CAT, WRONG)
        turn_of[playing, choice] = turn
        turns[playing] += 1
        mistakes[playing] += ~right
        turn += 1
        unfinished = (state[playing] == CAT).sum(1) < size
        if max_mistakes:
            unfinished &= mistakes[playing] < max_mistakes
        playing = playing[unfinished]
    return turn_of, turns, mistakes, illegal


def evaluate(scores, tests, limit=1000):
    """Plays puzzles it has never seen, always choosing its best cell."""
    results = {}
    for size, (regions, cats) in tests.items():
        _, turns, mistakes, illegal = play(scores, regions[:limit], cats[:limit], size, max_mistakes=LIVES)
        results[size] = dict(won=float((mistakes < LIVES).mean()), perfect=float((mistakes == 0).mean()), illegal=float(illegal.sum() / turns.sum()))
    return results

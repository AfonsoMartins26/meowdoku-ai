"""How the network plays a whole board in its head, without the game telling it anything.

It places its most certain cat, looks at the board again, places the next one, and so on. If a
cat clashes with another one it crosses that cell out and carries on. When the first idea does not
work, it tries many others at once, taking a few more risks.
"""
import numpy as np

from network import CAT, FREE, WRONG


def clashes(regions, size):
    """[a, b] is True when cells a and b cannot both hold a cat."""
    row, column = np.divmod(np.arange(size * size), size)
    rows, columns = abs(row[:, None] - row), abs(column[:, None] - column)
    return (rows == 0) | (columns == 0) | (regions[:, None] == regions) | ((rows < 2) & (columns < 2))


def attempt(scores, regions, size, tries, risk, random):
    """Plays the board `tries` times at once. Returns the order of the cats and how sure it was, for each try that worked."""
    clash, cells = clashes(regions, size), size * size
    state = np.zeros((tries, cells), np.uint8)
    order, sure = np.zeros((tries, size), int), np.zeros((tries, size), np.float32)
    placed, crossed_out = np.zeros(tries, int), np.zeros(tries, int)
    boards = np.broadcast_to(regions.astype(np.uint8), (tries, cells))
    playing = np.arange(tries)
    while len(playing):
        score = scores(boards[playing], state[playing], size)
        wish = score / risk + random.gumbel(size=score.shape) if risk > 0 else score
        choice = np.where(state[playing] == FREE, wish, -1e9).argmax(1)
        bad = ((state[playing] == CAT) & clash[choice]).any(1)
        good, bad = playing[~bad], playing[bad]
        cell = dict(zip(playing, choice))
        for t in bad:
            state[t, cell[t]] = WRONG
            crossed_out[t] += 1
        for t in good:
            state[t, cell[t]] = CAT
            order[t, placed[t]] = cell[t]
            sure[t, placed[t]] = 1 / (1 + np.exp(-score[np.where(playing == t)[0][0], cell[t]]))
            placed[t] += 1
        playing = playing[(placed[playing] < size) & (crossed_out[playing] <= size) & (state[playing] == FREE).any(1)]
    return [(order[t], sure[t], crossed_out[t]) for t in range(tries) if placed[t] == size]


def solve(scores, regions, size, random, patience=3):
    """Returns the cats in the order it wants to place them, how sure it is, and the ideas it needed.

    None means it could not solve the board. Every answer follows all the rules of the game,
    because cats that clash are never placed together.
    """
    regions, used = np.asarray(regions), 0
    for tries, risk in ((1, 0.0), (32, 0.5), (64, 0.8), (128, 1.0))[: patience + 1]:
        solved = attempt(scores, regions, size, tries, risk, random)
        if solved:
            order, sure, crossed_out = max(solved, key=lambda s: s[1].min())
            first_idea = tries == 1 and crossed_out == 0
            return dict(cells=order.tolist(), sure=[round(float(s), 4) for s in sure], ideas=1 if first_idea else used + 2)
        used += tries
    return None

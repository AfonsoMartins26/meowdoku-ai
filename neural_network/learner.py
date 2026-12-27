"""Keeps the network learning while it plays the real game.

It studies every level it finishes and, in between, looks for puzzles it still gets wrong, because
its own mistakes are what it learns the most from.

Two copies of the network take part. The *student* learns quickly and a bit nervously. The one that
plays follows it slowly, as an average of everything the student has been, which makes it steadier
and better. Nothing is kept if it starts to do worse at a fixed exam.
"""
import subprocess
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map

from game import play, read_puzzles, scorer, symmetries
from network import CAT, FREE, BoardNetwork
from train import loss


class PuzzleMaker:
    """New puzzles for practice, made by the `puzzle-generator` tool (see app/Sources/PuzzleGenerator)."""

    def __init__(self, tool):
        self.tool = str(tool)

    def make(self, size, count, seed):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "puzzles.bin"
            subprocess.run([self.tool, str(size), str(count), str(seed), str(file)], check=True, capture_output=True)
            return read_puzzles(file, size)


class Learner:
    LESSON = 0.3       # weight of the puzzles being studied; the rest is general practice
    FOLLOW = 0.01      # how fast the network that plays follows the student

    def __init__(self, network, original_weights, maker, seed=0, learning_rate=5e-5):
        """network: the one that plays, with whatever it has learned so far.
        original_weights: the ones it was shipped with. It may never do worse than them at the exam."""
        self.network, self.maker = network, maker
        self.random = np.random.default_rng(seed)
        self.scores = scorer(network)
        self.original = BoardNetwork(network.hidden, len(network.blocks))
        self.original.update(tree_map(mx.array, original_weights))
        self.exam, self.pass_mark = [], None
        self.student = BoardNetwork(network.hidden, len(network.blocks))
        self.student.update(tree_map(mx.array, network.parameters()))
        self.optimizer = optim.Adam(learning_rate=learning_rate)
        self.studied, self.practice = [], {}

    def exam_score(self):
        """How many puzzles of the exam it solves without a single mistake."""
        return sum(self._exam_part(self.scores, part) for part in self.exam)

    def _prepare_exam(self):
        """The same puzzles every time. To pass, it has to do about as well as the original network."""
        original, passed = scorer(self.original), 0
        for size in (10, 12, 14):
            self.exam.append((size, *self.maker.make(size, 150, 2026 + size)))
            yield
            passed += self._exam_part(original, self.exam[-1])
            yield
        self.pass_mark = passed - 5  # out of 450

    def study(self, size, regions, cats, steps):
        """Studies one puzzle. Returns False if what it learned was thrown away."""
        lesson = self.lesson(size, regions, cats, steps)
        while True:
            try:
                next(lesson)
            except StopIteration as end:
                return end.value

    def lesson(self, size, regions, cats, steps):
        """Studies one puzzle, together with earlier ones and a lot of general practice so that
        nothing is forgotten. It pauses (yields) after every little step, so that the app can ask
        something in the meantime."""
        if self.pass_mark is None:
            yield from self._prepare_exam()
        puzzle = (size, np.asarray(regions, np.uint8), np.asarray(cats, np.uint8))
        before = [tree_map(mx.array, n.parameters()) for n in (self.network, self.student)]
        self.studied = (self.studied + [puzzle])[-300:]
        learn = nn.value_and_grad(self.student, self._loss)
        for _ in range(steps):
            earlier = self.studied[self.random.integers(len(self.studied))]
            lessons = [(self.LESSON / 2, *self._turned(*p, 8)) for p in (puzzle, earlier)]
            lessons += [((1 - self.LESSON) / 2, *self._practice(96)) for _ in range(2)]
            _, gradient = learn(self.student, lessons)
            gradient, _ = optim.clip_grad_norm(gradient, 1.0)
            self.optimizer.update(self.student, gradient)
            self.network.update(tree_map(lambda mine, new: mine + self.FOLLOW * (new - mine), self.network.parameters(), self.student.parameters()))
            mx.eval(self.network.parameters(), self.student.parameters(), self.optimizer.state)
            yield
        passed = 0
        for part in self.exam:
            passed += self._exam_part(self.scores, part)
            yield
        if passed >= self.pass_mark:
            return True
        self.network.update(before[0])
        self.student.update(before[1])
        return False

    def find_mistakes(self, count=96):
        """Plays a batch of new puzzles and returns the ones it did not get right at once."""
        size = int(self.random.integers(10, 15))
        regions, cats = self._new_puzzles(size, count)
        mistakes = play(self.scores, regions, cats, size, max_mistakes=1)[2]
        return [(size, regions[i], cats[i]) for i in np.where(mistakes > 0)[0]]

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _exam_part(scores, part):
        size, regions, cats = part
        return int((play(scores, regions, cats, size, max_mistakes=1)[2] == 0).sum())

    @staticmethod
    def _loss(student, lessons):
        return sum(weight * loss(student, r, s, c, size) for weight, size, r, s, c in lessons)

    def _new_puzzles(self, size, count):
        return self.maker.make(size, count, int(self.random.integers(1 << 40)))

    def _practice(self, count):
        """Random moments of ordinary puzzles, all of one size."""
        size = int(self.random.integers(7, 15))
        if size not in self.practice or self.random.random() < 0.02:
            self.practice[size] = self._new_puzzles(size, 400)
        regions, cats = self.practice[size]
        pick = self.random.integers(len(regions), size=count)
        return self._moment(size, regions[pick], cats[pick])

    def _turned(self, size, regions, cats, count):
        """The same puzzle seen from random angles, at random moments."""
        way = symmetries(size)[self.random.integers(8, size=count)]
        return self._moment(size, regions[way], cats[way])

    def _moment(self, size, regions, cats):
        """Puts some of the cats on each board, as in the middle of a game."""
        some = self.random.random((len(regions), 1)) * 0.9
        state = np.where((cats == 1) & (self.random.random(cats.shape) < some), CAT, FREE).astype(np.uint8)
        return size, mx.array(regions), mx.array(state), mx.array(cats)

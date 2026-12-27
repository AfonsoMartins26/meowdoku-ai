"""Checks the networks and the way they play and learn.

    python -m unittest discover neural_network/tests
"""
import sys
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "neural_network"))
from button_network import ButtonReader, font
from close_network import CloseFinder, exam, scenes
from game import scorer, symmetries
from learner import Learner, PuzzleMaker
from network import FREE, BoardNetwork, load
from player import clashes, solve

TOOL = ROOT / "app/.build/release/puzzle-generator"


def follows_the_rules(regions, size, cells):
    clash = clashes(np.asarray(regions), size)
    return len(cells) == size and not any(clash[a, b] for i, a in enumerate(cells) for b in cells[:i])


class NewNetwork(unittest.TestCase):
    def setUp(self):
        mx.random.seed(0)
        self.random, self.network = np.random.default_rng(0), BoardNetwork(16, 2)

    def test_colours_are_only_names(self):
        """Swapping the numbers of the regions cannot change what it thinks, on any board size."""
        for size in (5, 9, 17):
            regions = self.random.integers(0, size, (2, size * size))
            regions[:, :size] = np.arange(size)
            state, names = self.random.integers(0, 3, regions.shape), self.random.permutation(size)
            a = self.network(mx.array(regions), mx.array(state), size)
            b = self.network(mx.array(names[regions]), mx.array(state), size)
            self.assertLess(float(mx.abs(a - b).max()), 1e-4)

    def test_answers_always_follow_the_rules(self):
        """Even an untrained network can only return boards without clashes, or give up."""
        regions = np.repeat(np.arange(6), 6)
        answer = solve(scorer(self.network, 128), regions, 6, self.random)
        if answer:
            self.assertTrue(follows_the_rules(regions, 6, answer["cells"]))


class TrainedNetworks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.network, cls.games = load(ROOT / "models/board_network.safetensors")
        cls.maker, cls.random = PuzzleMaker(TOOL), np.random.default_rng(0)

    def solve_new_puzzles(self, size, count):
        """Returns how many puzzles it solved, and how many of them with its first idea."""
        solved = first = 0
        scores = scorer(self.network, 128)
        for regions, cats in zip(*self.maker.make(size, count, 12345)):
            answer = solve(scores, regions, size, self.random)
            if answer:
                self.assertEqual(sorted(answer["cells"]), np.where(cats)[0].tolist())
                solved, first = solved + 1, first + (answer["ideas"] == 1)
        return solved, first

    def test_solves_puzzles_it_has_never_seen(self):
        for size, count, needed in ((6, 40, 40), (10, 40, 39), (14, 20, 18)):
            solved, _ = self.solve_new_puzzles(size, count)
            self.assertGreaterEqual(solved, needed, f"{size}x{size}")

    def test_solves_sizes_it_never_trained_on(self):
        solved, _ = self.solve_new_puzzles(16, 15)
        self.assertGreaterEqual(solved, 12)

    def test_learning_does_not_make_it_worse(self):
        network, _ = load(ROOT / "models/board_network.safetensors")
        learner = Learner(network, network.parameters(), self.maker)
        before = mx.array(network.readout.weight)
        for regions, cats in zip(*self.maker.make(12, 2, 777)):
            self.assertTrue(learner.study(12, regions, cats, steps=5), "what it learned was thrown away")
        self.assertGreater(float(mx.abs(network.readout.weight - before).max()), 0)
        self.assertGreaterEqual(learner.exam_score(), learner.pass_mark)

    def test_button_network_passes_its_exam(self):
        self.assertGreaterEqual(ButtonReader(ROOT / "models/button_network.safetensors").exam_score(), 92)  # of 96

    def test_finds_the_way_out_of_an_ad(self):
        """In corners it has never seen, and without tapping where there is nothing to close."""
        finder = CloseFinder(ROOT / "models/close_network.safetensors")
        found, elsewhere, fooled = exam(finder, scenes((60, 77, True)), scenes((60, 78, False)))
        self.assertGreaterEqual(found, 0.95)
        self.assertLessEqual(elsewhere, 0.02)
        self.assertLessEqual(fooled, 0.04)

    def test_notices_the_text_beside_a_skip_symbol(self):
        """A skip symbol that says "Open store" is not a plain way out."""
        from PIL import Image, ImageDraw
        finder = CloseFinder(ROOT / "models/close_network.safetensors")
        for text in ("", "Open store", "Abrir loja"):
            image = Image.new("RGB", (600, 360), (20, 20, 24))
            pen = ImageDraw.Draw(image)
            pen.polygon([(84, 88), (84, 112), (102, 100)], fill="white")
            pen.rectangle((103, 88, 107, 112), fill="white")
            pen.text((122, 100), text, font=font(0, 44), fill="white", anchor="lm")
            found = finder.find(np.asarray(image.resize((150, 90), 4), np.float32))
            self.assertIsNotNone(found, text)
            self.assertEqual((found["what"], found["labelled"]), ("skip", bool(text)), text)


if __name__ == "__main__":
    unittest.main()

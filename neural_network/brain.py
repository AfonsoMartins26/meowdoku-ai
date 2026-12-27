"""The brain of the Mac app: the three neural networks, waiting for questions.

The app sees the game and taps on it. Everything that has to be thought is asked here, one line of
JSON at a time, and answered the same way:

    {"id": 1, "do": "plan", "size": 8, "regions": [...]}        how would you solve this board?
    {"id": 2, "do": "look", "buttons": [{...}, ...]}            which of these buttons move the game on?
    {"id": 3, "do": "find_close", "corners": [{...}, ...]}      is there an X to close an ad in these corners?
    {"do": "study", "size": 8, "regions": [...], "cats": [...]} learn from this level
    {"do": "learn_button", "button": {...}}                     this button did move the game on

While nobody asks anything, it studies. What it learns is saved in the folder given by --memory.

    python neural_network/brain.py --models models --tool <puzzle-generator> --memory <folder>
"""
import argparse
import base64
import json
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from button_network import ButtonReader
from close_network import CloseFinder
from game import scorer
from learner import Learner, PuzzleMaker
from network import load, save
from player import solve

HOMEWORK = 20  # seconds spent looking for its own mistakes after each level


class Brain:
    def __init__(self, models, tool, memory):
        self.memory = Path(memory)
        self.memory.mkdir(parents=True, exist_ok=True)
        self.network, self.games = load(models / "board_network.safetensors")
        self.original = self.network.parameters()
        self.learned_file = self.memory / "board_network.safetensors"
        self.has_learned = self._restore()
        self.scores = scorer(self.network, batch=128)
        self.buttons = ButtonReader(models / "button_network.safetensors", self.memory / "button_network.safetensors")
        self.closer = CloseFinder(models / "close_network.safetensors")
        self.maker, self.learner = PuzzleMaker(tool), None
        self.random = np.random.default_rng()
        self.levels, self.homework, self.homework_until = [], [], 0.0
        self.lesson, self.lesson_about = None, None  # what it is studying right now

    def _restore(self):
        """Loads what it learned before, if it is for a network of this same shape."""
        try:
            learned, _ = load(self.learned_file)
            shapes = lambda n: [(k, v.shape) for k, v in nn.utils.tree_flatten(n.parameters())]
            if shapes(learned) == shapes(self.network) and all(bool(mx.isfinite(v).all()) for _, v in nn.utils.tree_flatten(learned.parameters())):
                self.network.update(learned.parameters())
                return True
        except Exception:
            pass
        return False

    def answer(self, question):
        do = question["do"]
        if do == "hello":
            return dict(games=self.games, has_learned=self.has_learned)
        if do == "plan":
            return dict(plan=solve(self.scores, question["regions"], question["size"], self.random, question.get("patience", 3)))
        if do == "look":
            return dict(opinions=[self.buttons.opinion(self._pixels(b)) for b in question["buttons"]])
        if do == "find_close":
            return dict(found=[self.closer.find(self._pixels(c)) for c in question["corners"]])
        if do == "study":
            self.levels.append(question)
        elif do == "learn_button":
            self.buttons.learn_that_it_moves_on(self._pixels(question["button"]))
        return {}

    @staticmethod
    def _pixels(button):
        return np.frombuffer(base64.b64decode(button["rgb"]), np.uint8).reshape(button["height"], button["width"], 3).astype(np.float32)

    def study_a_little(self):
        """One small step of studying, so that questions never have to wait for long. Returns
        what happened (nothing yet, most of the time), or None if there is nothing left to study."""
        if self.lesson:
            try:
                next(self.lesson)
                return {}
            except StopIteration as end:
                self.lesson = None
                return dict(self.lesson_about, kept=end.value)
        if self.levels:
            if self.learner is None:
                self.learner = Learner(self.network, self.original, self.maker, seed=int(time.time()))
            level = self.levels.pop(0)
            self.lesson = self.learner.lesson(level["size"], level["regions"], level["cats"], steps=24 if level.get("hard") else 12)
            self.lesson_about = dict(event="studied_level", again=level.get("again", False))
            self.homework_until = time.time() + HOMEWORK
            return {}
        if time.time() < self.homework_until:
            if self.homework:
                self.lesson, self.lesson_about = self.learner.lesson(*self.homework.pop(), steps=12), dict(event="studied_mistake")
            else:
                self.homework = self.learner.find_mistakes()
            return {}
        return None

    def save(self):
        save(self.network, self.learned_file, self.network.hidden, len(self.network.blocks), self.games)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--tool", type=Path, default=Path("app/.build/release/puzzle-generator"))
    p.add_argument("--memory", type=Path, required=True)
    a = p.parse_args()

    out = sys.stdout
    sys.stdout = sys.stderr  # nothing else may write among the answers

    def say(message):
        out.write(json.dumps(message) + "\n")
        out.flush()

    questions = queue.Queue()

    def listen():
        for line in sys.stdin:
            questions.put(line)
        questions.put(None)  # the app is gone

    threading.Thread(target=listen, daemon=True).start()
    brain = Brain(a.models, a.tool, a.memory)
    studying = False
    while True:
        try:
            line = questions.get(timeout=None if not studying else 0.0)
        except queue.Empty:
            line = ""
        if line is None:
            break
        try:
            if line.strip():
                question = json.loads(line)
                reply = brain.answer(question)
                if "id" in question:
                    say(dict(id=question["id"], **reply))
                studying = studying or bool(brain.levels)
            elif studying:
                news = brain.study_a_little()
                if news is None:
                    studying = False
                    say(dict(event="resting"))
                else:
                    if news.get("kept"):
                        brain.save()
                    if news:
                        say(news)
        except Exception:
            traceback.print_exc()
            if line.strip() and '"id"' in line:
                say(dict(id=json.loads(line).get("id"), error=traceback.format_exc(limit=1)))
            brain.lesson = None


if __name__ == "__main__":
    main()

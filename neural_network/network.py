"""The neural network that plays Meowdoku.

It looks at a board and gives every cell a score: how sure it is that there is a cat there.

Nothing in it depends on the size of the board. A cell starts out knowing only whether it is
free, holds a cat or was a wrong guess. Then, in each block, it looks at eight *views* of the
board and works out something new from them:

    1. itself               5. its neighbours
    2. its row              6. the whole board
    3. its column           7. the part of its region in its own row
    4. its region           8. the part of its region in its own column

Rows, columns and regions are looked at in two ways: half of the features are averaged ("what is
this row like?") and the other half keep the biggest value ("is there any cell like this in the
row?"). Neither answer grows with the board, and that is what lets the network play sizes it has
never seen.

    cells -> embed -> [ gather 8 views -> mix -> ReLU -> revise -> + ] x blocks -> readout -> scores

Nobody tells it the rules. That each row, column and region holds a single cat, and that cats
never touch, is something it has to discover by playing (see train.py).
"""
import mlx.core as mx
import mlx.nn as nn
import numpy as np

INPUTS = 3   # cat, wrong guess, free
VIEWS = 8

FREE, CAT, WRONG = 0, 1, 2

mx.set_cache_limit(2**29)  # without this MLX hoards ~17 GB and the Mac starts swapping
_neighbours = {}


def neighbours(size):
    """Matrix that averages the (up to 8) cells around each cell."""
    if size not in _neighbours:
        row, column = np.divmod(np.arange(size * size), size)
        near = (abs(row[:, None] - row) <= 1) & (abs(column[:, None] - column) <= 1)
        np.fill_diagonal(near, False)
        _neighbours[size] = mx.array(near.astype(np.float32) / 8)
    return _neighbours[size]


class Block(nn.Module):
    """One step of reasoning: gather the eight views, mix them, and revise every cell."""

    def __init__(self, hidden):
        super().__init__()
        self.mix = nn.Linear(VIEWS * hidden, hidden)
        self.revise = nn.Linear(hidden, hidden)
        self.revise.weight = self.revise.weight * 0.1  # start with small steps

    def __call__(self, cells, size, member):
        batch, count, hidden = cells.shape
        grid = cells.reshape(batch, size, size, hidden)          # row, column, features
        region = member.reshape(batch, size, size, size)         # row, column, region (one-hot)
        flat = lambda x: mx.broadcast_to(x, grid.shape).reshape(cells.shape)
        half = hidden // 2

        def average_and_biggest(average, biggest):
            return mx.concatenate([average[..., :half], biggest], -1)

        row = average_and_biggest(grid.mean(2, keepdims=True), grid[..., half:].max(2, keepdims=True))
        column = average_and_biggest(grid.mean(1, keepdims=True), grid[..., half:].max(1, keepdims=True))

        region_size = member.sum(1)                              # cells in each region
        biggest = mx.where(member[..., None] > 0, cells[:, :, None, half:], -1e4).max(1)
        average = member.transpose(0, 2, 1) @ cells / region_size[..., None]
        same_region = member @ average_and_biggest(average, biggest)

        # how much of its region lies in its own row, and in its own column
        my_region_size = (member * region_size[:, None, :]).sum(-1).reshape(batch, size, size, 1)
        region_in_row = region @ (region.transpose(0, 1, 3, 2) @ grid) / my_region_size
        region_t, grid_t = region.transpose(0, 2, 1, 3), grid.transpose(0, 2, 1, 3)
        region_in_column = (region_t @ (region_t.transpose(0, 1, 3, 2) @ grid_t)).transpose(0, 2, 1, 3) / my_region_size
        whole_board = mx.broadcast_to(cells.mean(1, keepdims=True), cells.shape)

        views = [cells, flat(row), flat(column), same_region, neighbours(size) @ cells, whole_board, flat(region_in_row), flat(region_in_column)]
        return cells + self.revise(nn.relu(self.mix(mx.concatenate(views, -1))))


class BoardNetwork(nn.Module):
    def __init__(self, hidden=64, blocks=6):
        super().__init__()
        self.hidden = hidden
        self.embed = nn.Linear(INPUTS, hidden)
        self.blocks = [Block(hidden) for _ in range(blocks)]
        self.readout = nn.Linear(hidden, 1)

    def __call__(self, regions, state, size):
        """regions: colour of each cell. state: FREE, CAT or WRONG for each cell."""
        inputs = mx.stack([state == CAT, state == WRONG, state == FREE], -1).astype(mx.float32)
        member = (regions[..., None] == mx.arange(size)).astype(mx.float32)
        cells = self.embed(inputs)
        for block in self.blocks:
            cells = block(cells, size, member)
        return self.readout(cells)[..., 0]


def count_weights(network):
    return sum(value.size for _, value in nn.utils.tree_flatten(network.parameters()))


def save(network, path, hidden, blocks, games):
    mx.save_safetensors(str(path), dict(nn.utils.tree_flatten(network.parameters())), {"hidden": str(hidden), "blocks": str(blocks), "games": str(games)})


def load(path):
    """Builds the network stored in a .safetensors file. Returns it and the number of games it has played."""
    weights, info = mx.load(str(path), return_metadata=True)
    network = BoardNetwork(int(info["hidden"]), int(info["blocks"]))
    network.load_weights(list(weights.items()))
    return network, int(info["games"])

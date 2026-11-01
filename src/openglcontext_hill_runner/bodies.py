"""The hill as bodies in the engine's physics world, made as the runner nears them. No GL.

Each chunk of the hill within reach of the runner has

* a ground body, a height field of the footing on a half-metre lattice (:class:`ChunkGround`),
* a static box for each log, gate and wall, with the top and depth the rules give it,
* a trigger for each crevice, coin and jewel,
* and, where a cave runs through it, a static triangle mesh of the tunnel's walls and ceiling.

The rules judge a hit from bands and lanes, so the barriers and the tunnel are bodies the runner's
character walks through (``blocks_characters=False``): rays, the camera's sweep (all but the logs
and boughs, :attr:`HillBodies.crossings`) and the coins a hit throws meet them, and the runner
passes through an obstacle it is recovering from as the rules let it. The ground is solid.

The bodies of a chunk are made when it comes within :data:`AHEAD` metres and removed when it is
more than :data:`BEHIND` metres behind.
"""
import math
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from OpenGLContext.physics.body import Body
from OpenGLContext.physics.proxy import Proxy
from OpenGLContext.physics.service import Physics

from openglcontext_hill_runner import course as c
from openglcontext_hill_runner.landscape import Landscape

#: Metres between the points of the ground's lattice, across and down the hill: the lattice the
#: ground mesh is made on.
STEP = 0.5
#: Metres of ground each side of the outermost path of a chunk: room for the coins a hit throws
#: to land in.
MARGIN = 16.0
#: How far ahead of the runner, and how far behind, chunks have bodies, in metres.
AHEAD = 150.0
BEHIND = 40.0
#: The radius of the ball a coin is, which is the half height the rules give a coin.
COIN_RADIUS = c.COIN_HALF_HEIGHT


class ChunkGround:
    """The footing of one chunk, on a lattice, as the height a ground body answers.

    The lattice is aligned to multiples of :data:`STEP` across and down the hill, so the grounds
    of neighbouring chunks agree in the half-metre they share and a character crosses from one to
    the next with no step. It reaches :data:`MARGIN` metres beyond the outermost path of the
    chunk, wherever the trail wanders and the forks draw away.
    """

    def __init__(self, land: Landscape, index: int) -> None:
        course = land.course
        first = index * c.CHUNK_LENGTH - STEP
        last = (index + 1) * c.CHUNK_LENGTH + STEP
        across = [course.lane_x(lane, float(d)) for d in np.linspace(first, last, 25)
                  for lane in course.lanes_at(float(d))]
        self.x0 = math.floor((min(across) - MARGIN) / STEP) * STEP
        self.d0 = first
        columns = int(math.ceil((max(across) + MARGIN - self.x0) / STEP)) + 1
        rows = int(round((last - first) / STEP)) + 1
        x, d = np.meshgrid(self.x0 + STEP * np.arange(columns), first + STEP * np.arange(rows))
        #: Heights, one row for each lattice row down the hill and one column for each across.
        self.grid = np.asarray(land.footing(x, d))
        #: ``((x_min, z_min), (x_max, z_max))`` in the world's coordinates.
        self.extent = ((self.x0, -last), (self.x0 + STEP * (columns - 1), -first))

    def proxy(self) -> Proxy:
        """The ground as the engine's height field: the lattice itself, which the world reads
        heights and slopes from in one lookup and which a character's step is the cheaper for
        than a function it has to call for each of them."""
        (x0, z0), _high = self.extent
        return Proxy.heightfield(self.grid[::-1].copy(), origin=(x0, 0.0, z0), spacing=STEP)

    def sample(self, x: Any, z: Any) -> np.ndarray:
        """The footing at ``(x, z)``, interpolated between the lattice points around it."""
        x, z = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64))
        rows, columns = self.grid.shape
        column = np.clip((x - self.x0) / STEP, 0.0, columns - 1.000001)
        row = np.clip((-z - self.d0) / STEP, 0.0, rows - 1.000001)
        j, i = row.astype(np.intp), column.astype(np.intp)
        fj, fi = row - j, column - i
        grid = self.grid
        return np.asarray(grid[j, i] * (1 - fj) * (1 - fi) + grid[j + 1, i] * fj * (1 - fi)
                          + grid[j, i + 1] * (1 - fj) * fi + grid[j + 1, i + 1] * fj * fi)


@dataclass
class _Resident:
    """The bodies of one chunk."""

    ground: Body
    surface: ChunkGround
    barriers: dict[c.Obstacle, Body] = field(default_factory=dict)
    treasure: dict[tuple[int, int], tuple[c.Coin, Body]] = field(default_factory=dict)
    walls: Body | None = None


#: The kinds of obstacle a runner gets past by jumping or sliding, not by changing path.
CROSSED = frozenset((c.Kind.LOW, c.Kind.HIGH))


class HillBodies:
    """The bodies of the hill near the runner, kept current as the runner runs.

    ``walls`` is the mapping of chunk to tunnel mesh that
    :attr:`~openglcontext_hill_runner.tiles.HillTiles.walls` fills as tiles arrive; the walls of a
    chunk get their body once the chunk is near and its tile has come, and entries the runner has
    passed are dropped from it.
    """

    def __init__(self, physics: Physics, land: Landscape,
                 walls: "MutableMapping[int, tuple[np.ndarray, np.ndarray]] | None" = None) -> None:
        self.physics = physics
        self.land = land
        self._walls = walls if walls is not None else {}
        self._chunks: dict[int, _Resident] = {}
        self._taken: set[tuple[int, int]] = set()

    # -- what is here --
    @property
    def chunks(self) -> list[int]:
        """The chunks that have bodies, in order down the hill."""
        return sorted(self._chunks)

    @property
    def grounds(self) -> list[Body]:
        """The ground bodies, in order down the hill."""
        return [self._chunks[key].ground for key in self.chunks]

    @property
    def walled(self) -> set[int]:
        """The chunks whose tunnel walls have a body."""
        return {key for key, there in self._chunks.items() if there.walls is not None}

    @property
    def obstacles(self) -> list[c.Obstacle]:
        """The obstacles that have bodies."""
        return [thing for there in self._chunks.values() for thing in there.barriers]

    @property
    def crossings(self) -> list[Body]:
        """The bodies of the logs, rocks and boughs: what the runner jumps over or slides under.

        The camera's sweep leaves them out. The runner passes them with the camera behind it, and
        one crossing the arm hides the runner for a moment at most.
        """
        return [body for there in self._chunks.values() for thing, body in there.barriers.items()
                if thing.kind in CROSSED]

    def body_of(self, thing: "c.Obstacle | c.Coin") -> Body | None:
        """The body of an obstacle or a coin, or None where it has none: not near, or taken."""
        for there in self._chunks.values():
            if isinstance(thing, c.Coin):
                found = there.treasure.get(thing.ident)
                if found is not None:
                    return found[1]
            elif thing in there.barriers:
                return there.barriers[thing]
        return None

    def footing(self, x: Any, d: Any) -> Any:
        """The height of the ground at ``x`` across the hill and ``d`` metres down it, as the
        ground body has it: what the character stands on. A number for numbers, an array for
        arrays."""
        if np.ndim(x) == 0 and np.ndim(d) == 0:
            there = self._chunks.get(c.chunk_index(float(d)))
            if there is None:
                return float(self.land.footing(x, d))
            return float(there.surface.sample(x, -d))
        x, d = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(d, dtype=np.float64))
        keys = np.maximum(0, np.floor_divide(d, c.CHUNK_LENGTH)).astype(np.intp)
        first, last = int(keys.min()), int(keys.max())
        if first == last:
            return self._footing_in(first, x, d)
        out = np.empty(d.shape)
        for key in range(first, last + 1):
            here = keys == key
            if here.any():
                out[here] = self._footing_in(key, x[here], d[here])
        return out

    def _footing_in(self, key: int, x: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The footing at arrays ``x`` and ``d`` that are all in chunk ``key``."""
        there = self._chunks.get(key)
        if there is None:
            return np.asarray(self.land.footing(x, d), dtype=np.float64)
        return there.surface.sample(x, -d)

    # -- keeping up with the runner --
    def update(self, distance: float) -> None:
        """Have bodies for the chunks from :data:`BEHIND` metres behind ``distance`` to
        :data:`AHEAD` metres ahead, and none for the others."""
        first = c.chunk_index(distance - BEHIND)
        last = c.chunk_index(distance + AHEAD)
        for key in [key for key in self._chunks if not first <= key <= last]:
            self._drop(key)
        for key in range(first, last + 1):
            if key not in self._chunks:
                self._chunks[key] = self._make(key)
        for key in [key for key in self._walls if key < first]:
            del self._walls[key]
        for key in range(first, last + 1):
            there = self._chunks[key]
            if there.walls is None and key in self._walls:
                points, triangles = self._walls[key]
                there.walls = self.physics.add_static(None, proxy=Proxy.trimesh(points, triangles),
                                                      blocks_characters=False)

    def took(self, coin: c.Coin) -> None:
        """The runner took ``coin``: its trigger goes, and does not come back."""
        self._taken.add(coin.ident)
        there = self._chunks.get(coin.ident[0])
        found = None if there is None else there.treasure.pop(coin.ident, None)
        if found is not None:
            self.physics.remove(found[1])

    def close(self) -> None:
        """Remove every body."""
        for key in list(self._chunks):
            self._drop(key)

    # -- making them --
    def _make(self, key: int) -> _Resident:
        physics, land = self.physics, self.land
        chunk = land.course.chunk(key)
        ground = ChunkGround(land, key)
        there = _Resident(physics.add_static(None, proxy=ground.proxy()), ground)
        for thing in chunk.obstacles:
            there.barriers[thing] = self._barrier(thing)
        for coin in chunk.coins:
            if coin.ident not in self._taken:
                there.treasure[coin.ident] = (coin, self._coin(coin))
        return there

    def _drop(self, key: int) -> None:
        there = self._chunks.pop(key)
        bodies = [there.ground, *there.barriers.values(), *(body for _, body in there.treasure.values())]
        if there.walls is not None:
            bodies.append(there.walls)
        for body in bodies:
            self.physics.remove(body)

    def _barrier(self, thing: c.Obstacle) -> Body:
        """A box across the paths ``thing`` blocks, from the bottom of its band to the top, turned
        to the way the trail runs there. A crevice is a volume to be in and stops nothing."""
        course = self.land.course
        d = thing.distance
        xs = [course.lane_x(lane, d) for lane in thing.lanes]
        x = (xs[0] + xs[-1]) / 2.0
        bottom, top = thing.kind.band
        ground = float(self.land.footing(x, d))
        turn = -math.atan((course.lane_x(thing.lane, d + 1.0) - course.lane_x(thing.lane, d - 1.0)) / 2.0)
        proxy = Proxy.box(((xs[-1] - xs[0]) + 2 * c.OBSTACLE_HALF_WIDTH, top - bottom, thing.depth))
        where = {'translation': (x, ground + (bottom + top) / 2.0, -d), 'rotation': (0.0, 1.0, 0.0, turn)}
        if thing.kind is c.Kind.CREVICE:
            return self.physics.add_trigger(None, proxy=proxy, **where)
        return self.physics.add_static(None, proxy=proxy, blocks_characters=False, **where)

    def _coin(self, coin: c.Coin) -> Body:
        """A ball where the coin hangs, over its path."""
        d = coin.distance
        at = (self.land.course.lane_x(coin.lane, d), float(c.ground_height(d)) + coin.height, -d)
        return self.physics.add_trigger(None, proxy=Proxy.sphere(COIN_RADIUS), translation=at)

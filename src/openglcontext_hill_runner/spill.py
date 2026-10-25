"""Coins that fly from the runner at a hit, as dynamic bodies in the physics world.

They fall on the hill's ground, bounce and settle, and are removed after :data:`LIFETIME`
seconds. Nothing in the rules reads them: the coins a hit costs are counted out by the game.
"""
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from OpenGLContext import entropy
from OpenGLContext.physics.body import Body
from OpenGLContext.physics.proxy import Proxy
from OpenGLContext.physics.service import Physics
from OpenGLContext.scenegraph.basenodes import Group

#: Coins thrown by one hit, the most that exist at once, and how long one lasts, in seconds.
COINS = 12
MOST = 48
LIFETIME = 4.0
#: A coin's size and weight, in metres and kilograms.
RADIUS = 0.12
MASS = 0.02
#: How hard they are thrown, in metres a second: up, and out in every direction.
UP = (3.0, 7.0)
OUT = 3.0


class Spill(Group):
    """The coins thrown by hits: a node holding one child for each, driven by its body."""

    def __init__(self, physics: Physics, node: Callable[[], Any], seed: int | None = None) -> None:
        """``node`` makes the node a coin is shown as; ``seed`` fixes how they scatter."""
        super().__init__()
        self.physics = physics
        self._node = node
        self._rng = np.random.default_rng(seed) if seed is not None else entropy.generator('hill-runner.spill')
        self._thrown: list[tuple[float, Body]] = []

    @property
    def bodies(self) -> list[Body]:
        """The bodies of the coins in flight or at rest, oldest first."""
        return [body for _, body in self._thrown]

    def scatter(self, at: Sequence[float], now: float) -> None:
        """Throw :data:`COINS` coins up and out from ``at``, at time ``now`` in seconds."""
        origin = np.asarray(at, dtype=np.float64)
        shown = list(self.children)
        for _ in range(COINS):
            while len(self._thrown) >= MOST:
                self._release(0)
                shown.pop(0)
            node = self._node()
            body = self.physics.add_dynamic(node, proxy=Proxy.sphere(RADIUS), mass=MASS,
                                            material='rubber', translation=tuple(origin))
            around = self._rng.uniform(0.0, 2.0 * np.pi)
            body.set_velocity((OUT * np.cos(around) * self._rng.random(), self._rng.uniform(*UP),
                               OUT * np.sin(around) * self._rng.random()))
            self._thrown.append((now, body))
            shown.append(node)
        self.children = shown

    def update(self, now: float) -> None:
        """Remove the coins older than :data:`LIFETIME` seconds at time ``now``."""
        count = 0
        while count < len(self._thrown) and now - self._thrown[count][0] >= LIFETIME:
            count += 1
        if count:
            for _ in range(count):
                self._release(0)
            self.children = self.children[count:]

    def clear(self) -> None:
        """Remove every coin."""
        while self._thrown:
            self._release(0)
        self.children = []

    def _release(self, index: int) -> None:
        _, body = self._thrown.pop(index)
        body.remove()

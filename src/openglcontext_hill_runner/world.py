"""The physics world a run happens in, and the height of the ground in it. No GL.

A :class:`World` is the engine's physics service seen by the game: the runner's character is made
in it, the service's frame steps the world and the character together, and ``ground(x, d)`` says how high the ground is at ``x`` across the hill
and ``d`` metres down it, which is what the runner's height above the ground is measured from.

The window's world is the context's own ``physics``, with the hill's bodies in it
(:class:`~openglcontext_hill_runner.bodies.HillBodies`). :meth:`World.level` is a world of its
own with level ground at height 0, for rules that need no hill.
"""
from collections.abc import Callable
from typing import Any

import numpy as np
from OpenGLContext.character.locomotion import ClipMap
from OpenGLContext.character.ragdoll import RagdollRig
from OpenGLContext.physics import CharacterCapabilities
from OpenGLContext.physics.character import Character
from OpenGLContext.physics.service import Physics
from OpenGLContext.physics.settings import PhysicsDefinition

#: The fixed steps a second, and the longest frame the world steps, in seconds: the time of a
#: longer frame past this is not stepped.
TICK_HZ = 120.0
LONGEST_FRAME = 0.05


def definition(gravity: float, tick_hz: float = TICK_HZ) -> PhysicsDefinition:
    """How the game wants its physics world: stepped inline at ``tick_hz`` steps a second, with
    only the bodies the game adds, under gravity of ``gravity`` metres a second squared."""
    return PhysicsDefinition(mode='inline', tickHz=tick_hz, maxCatchUp=LONGEST_FRAME,
                             colliders='explicit', gravity=(0.0, -gravity, 0.0))


class _Level:
    """Ground at height 0 everywhere."""

    @staticmethod
    def sample(x: Any, z: Any) -> np.ndarray:
        return np.zeros(np.broadcast(np.asarray(x), np.asarray(z)).shape)


class World:
    """A physics service, the ground in it and the model the runner wears.

    ``ground(x, d)`` answers the height of the ground; the level world's is 0. ``ground`` given
    here takes numbers or arrays, as :meth:`heights` asks it for many places at once. ``model`` is a
    :class:`~OpenGLContext.character.model.CharacterModel`, and ``clips`` the
    :class:`~OpenGLContext.character.locomotion.ClipMap` that plays it; a world with no model
    makes characters that have no body to show. A model with a humanoid skeleton falls as a
    ragdoll: ``ragdoll_rig`` is its :class:`~OpenGLContext.character.ragdoll.RagdollRig`, built
    from the model by the first :meth:`spawn` where None and kept for the next. ``owned`` says the
    world is the game's alone, which :meth:`close` closes.
    """

    def __init__(self, physics: Physics, ground: Callable[[Any, Any], Any] | None = None,
                 model: Any = None, clips: ClipMap | None = None, owned: bool = False,
                 ragdoll_rig: RagdollRig | None = None) -> None:
        self.physics = physics
        self.model = model
        self.clips = clips
        self.owned = owned
        self.ragdoll_rig = ragdoll_rig
        self._ground = ground

    @classmethod
    def level(cls, gravity: float, tick_hz: float = TICK_HZ) -> "World":
        """A world of its own with ground at height 0, gravity of ``gravity`` metres a second squared
        and ``tick_hz`` steps a second."""
        physics = Physics(definition(gravity, tick_hz))
        physics.add_ground(_Level())
        return cls(physics, owned=True)

    def ground(self, x: float, d: float) -> float:
        """The height of the ground at ``x`` across the hill and ``d`` metres down it."""
        return 0.0 if self._ground is None else float(self._ground(x, d))

    def heights(self, x: Any, d: Any) -> np.ndarray:
        """The heights of the ground at arrays ``x`` across the hill and ``d`` down it, in one call."""
        if self._ground is None:
            return _Level.sample(x, d)
        return np.asarray(self._ground(x, d), dtype=np.float64)

    def spawn(self, capabilities: CharacterCapabilities, feet: tuple[float, float, float],
              gravity: float) -> Character:
        """A character with its feet at ``feet``, which the service's frame steps and animates;
        wearing a humanoid model, it falls as a ragdoll (:attr:`Character.ragdoll`)."""
        falls = self.model is not None and getattr(self.model, 'humanoid', None) is not None
        found = self.physics.add_character(
            capabilities=capabilities, position=feet, gravity=gravity, model=self.model,
            animations=self.clips, ragdoll=(self.ragdoll_rig or True) if falls else None)
        if found.ragdoll is not None:
            self.ragdoll_rig = found.ragdoll.rig
        self.physics.flush()
        return found

    def close(self) -> None:
        """Close the physics service where this world made it."""
        if self.owned:
            self.physics.close()

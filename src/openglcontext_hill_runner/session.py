"""One run, advanced a frame at a time: the rules, the pilot, the sounds, the physics world and
the camera. No GL.

A frame of a run has three parts: :meth:`Session.before_frame` gives the pilot's commands, the
physics service's frame steps the world and the runner with the rules in each step, and
:meth:`Session.after_frame` takes what happened, keeps the hill's bodies near the runner and moves
the camera. The window's context runs the service's frame between its ``OnIdle`` and its frame
hook; :meth:`Session.step` runs all three where there is no window. The runner's body is a
character in the physics world, which moves its model; the camera is :attr:`Session.chase`.
"""
from dataclasses import dataclass, field
from typing import Any

from OpenGLContext.character.locomotion import ClipMap
from OpenGLContext.physics.service import Physics

from openglcontext_hill_runner import cues
from openglcontext_hill_runner import world as w
from openglcontext_hill_runner.bodies import HillBodies
from openglcontext_hill_runner.chase import Chase
from openglcontext_hill_runner.events import Event
from openglcontext_hill_runner.game import Game, State
from openglcontext_hill_runner.landscape import Landscape
from openglcontext_hill_runner.pilot import Pilot
from openglcontext_hill_runner.runner import GRAVITY

#: Seconds the fall is shown before the end-of-run screen.
GAME_OVER_DELAY = 1.4
#: The longest time a frame may run for, in seconds: a stall in the window does not throw the
#: runner down the hill.
MAX_FRAME = w.LONGEST_FRAME


@dataclass
class Frame:
    """What one step of a session asks the window to play and show."""

    #: The seconds the step ran for.
    dt: float
    sounds: list[cues.Sound]
    events: list[Event] = field(default_factory=list)


class Session:
    """A run on a landscape, played by the keys or, with ``demo``, by the pilot.

    ``physics`` is the world the run happens in, the window's ``physics``; a session with none
    has a world of its own. ``model`` is the runner's :class:`CharacterModel`, which the engine's
    animation plays, and ``clips`` the :class:`ClipMap` that says how. ``walls`` is where the
    tunnels' meshes are as the tiles arrive, and ``platform`` the camera the window shows.
    ``ragdoll_rig`` is the ragdoll the model falls as, built by an earlier session
    (:attr:`World.ragdoll_rig <openglcontext_hill_runner.world.World.ragdoll_rig>`); None builds it.
    """

    def __init__(self, land: Landscape, demo: bool = False, physics: Physics | None = None,
                 model: Any = None, clips: ClipMap | None = None, walls: Any = None,
                 platform: Any = None, ragdoll_rig: Any = None) -> None:
        self.land = land
        self.course = land.course
        self.physics = physics if physics is not None else Physics(w.definition(GRAVITY))
        #: The hill's bodies in the physics world, kept near the runner.
        self.bodies = HillBodies(self.physics, land, walls)
        self.bodies.update(0.0)
        self.world = w.World(self.physics, ground=self.bodies.footing, model=model, clips=clips,
                             owned=physics is None, ragdoll_rig=ragdoll_rig)
        self.game = Game(self.course, self.world)
        self.chase = Chase(self.game, platform, sweep=self._sweep)
        self.pilot = Pilot(self.game) if demo else None
        self._crashed_for = 0.0
        self.chase.advance(0.0)

    def _sweep(self, origin: Any, direction: Any, distance: float, radius: float) -> float | None:
        """How far a sphere goes before it meets something that is not the runner, the ground or
        an obstacle the runner jumps, slides or hops past.

        The ground is left out because the camera's rule keeps it above the ground, and stepping a
        sphere along an arm against a height field costs more than the rest of the frame.
        """
        return self.physics.sweep_sphere(
            origin, direction, distance, radius,
            skip=[self.game.runner.character.body, *self.bodies.grounds, *self.bodies.barriers])

    def close(self) -> None:
        """Take the run out of the physics world, and close the world if the session made it."""
        self.game.close()
        self.bodies.close()
        self.world.close()

    def place(self, distance: float) -> None:
        """Start the run ``distance`` metres down the hill: the hill's bodies made there, the runner
        standing on it and the camera behind it."""
        self.bodies.update(distance)
        self.game.runner.place(distance)
        self.chase.advance(0.0)
        self.chase.camera.snap()
        self.chase.advance(0.0)

    @property
    def demo(self) -> bool:
        """Whether the pilot is playing. Set it to hand the run to the pilot or take it back."""
        return self.pilot is not None

    @demo.setter
    def demo(self, playing: bool) -> None:
        if playing and self.pilot is None:
            self.pilot = Pilot(self.game)
        elif not playing:
            self.pilot = None

    @property
    def over(self) -> bool:
        """Whether the fall has been on screen long enough for the end-of-run screen."""
        return self._crashed_for >= GAME_OVER_DELAY

    def step(self, dt: float) -> Frame:
        """Run a frame of ``dt`` seconds, at most :data:`MAX_FRAME`, with no window: the pilot's
        commands, the physics service's frame and what follows it."""
        dt = min(dt, MAX_FRAME)
        self.before_frame()
        self.physics.frame(dt)
        return self.after_frame(dt)

    def before_frame(self) -> None:
        """Give the commands of this frame where the pilot plays: before the physics frame, as the
        player's keys are."""
        if self.pilot is not None and self.game.state is State.RUNNING:
            self.pilot.drive()

    def after_frame(self, dt: float) -> Frame:
        """After the physics frame of ``dt`` seconds: what happened, the hill's bodies kept near the
        runner, and the camera moved on."""
        game = self.game
        # The runner's own commands (a jump asked for between frames) are heard
        # with the frame that carries them out.
        events = game.heard()
        for coin in game.drain_picked():
            self.bodies.took(coin)
        self.bodies.update(game.runner.distance)
        if game.state is State.CRASHED:
            self._crashed_for += dt
        self.chase.advance(dt)
        return Frame(dt, cues.sounds_for(events), events)

"""The camera behind the runner: the engine's follow camera, set for this hill, and the one rule
the caves add. No GL.

:class:`~OpenGLContext.move.followcam.FollowCamera` does the following: the look point glides to
a point a little ahead of the runner, the camera stands back from it and further back the faster
the runner goes, and the arm is shortened to what a sphere swept along it meets between the camera
and the runner (the walls and roof of a tunnel, a wall across the path). The camera follows the
runner where the frame draws it. :class:`Chase` points the arm along the
runner's path, and under a low roof ducks the camera below it, to the side of the runner once it
has sunk so that the runner does not hide what is ahead.
"""
import math
from collections.abc import Callable
from typing import Any

import numpy as np
from OpenGLContext.move.followcam import FollowCamera, Sweep

from openglcontext_hill_runner import course as c
from openglcontext_hill_runner.game import Game
from openglcontext_hill_runner.runner import MAX_SPEED

#: Metres ahead of the runner that the camera looks, and above the ground.
LOOK_AHEAD = 3.0
HEIGHT = 1.1
#: Seconds the look point takes to glide to the point it follows, which is also the seconds of the
#: runner's velocity it is moved ahead by, so that it keeps no lag at a steady speed.
SMOOTH_TIME = 0.15
#: The part of a jump's height that lifts the view.
JUMP_LIFT = 0.5
#: How far ahead the trail's heading is measured, in metres.
HEADING_AHEAD = 6.0
#: The camera stands this far behind the point it looks at along the runner's path, and this
#: far above it, in metres: above head height, with the whole figure in the lower half of the
#: picture, a stride's trailing foot and a slide included, and the top of a jump below its top.
CAMERA_BACK = 6.2
CAMERA_UP = 2.5
#: The follow camera stands this much further off at full speed, as a fraction of its offset.
PULL_BACK_MAX = 0.08
#: Under a ceiling the camera stands this far below it at most. It glides to the height the ceiling
#: ahead allows, a critically damped move that takes CEILING_TIME seconds to cover most of the way,
#: and it starts as soon as the lowest ceiling within LEAD_TIME seconds of running ahead of the
#: camera comes down, and no later than the ceiling reaches it: it never stands higher than the
#: ceiling over the next AHEAD_OF_CAMERA metres allows.
CEILING_CLEARANCE = 0.75
#: The camera stands at least this far above the floor beneath it, which on a slope or toward the
#: side of a tunnel is higher than the floor at the point looked at, and wins over the ceiling
#: where there is no room for both.
FLOOR_CLEARANCE = 1.0
CEILING_TIME = 0.45
LEAD_TIME = 0.9
AHEAD_OF_CAMERA = 2.5
#: Where the camera has sunk to head height behind the runner, the runner fills the view along the
#: floor. It then stands SIDE_STEP metres to the right of the runner's path and looks LOOK_ASIDE
#: metres to the left of where it would look, across the room and not along the runner's back, by
#: as much as it has sunk; it has sunk fully when it is SIDE_SINKING metres below where it stands
#: in the open.
SIDE_STEP = 1.1
LOOK_ASIDE = 1.2
SIDE_SINKING = 0.8
#: Metres ahead of the camera whose ground it is kept above.
FLOOR_AHEAD = 2.0
#: The sphere the arm is swept with, and how far out along the arm past the runner the camera
#: stays when the arm is pulled in, in metres.
AVOID_RADIUS = 0.25
MIN_ARM = 0.5
#: The places the floor under the camera is read at, across and down the hill from it: where it
#: stands and as far to the side as it steps, a metre behind, there and FLOOR_AHEAD on.
_FLOOR_ACROSS = np.repeat([0.0, SIDE_STEP * (1.0 + PULL_BACK_MAX)], 3)
_FLOOR_ALONG = np.tile([-1.0, 0.0, FLOOR_AHEAD], 2)


class Chase:
    """Works out where the camera is, from the runner, each frame.

    ``sweep`` is how far a sphere goes before it meets something, as a physics service's
    ``sweep_sphere`` answers (see :class:`~OpenGLContext.move.followcam.FollowCamera`), and
    ``platform`` the view platform :meth:`apply` moves. ``ground(x, d)`` is the height of the floor
    at arrays ``x`` across the hill and ``d`` down it, which the camera is kept above; the game's
    world's :meth:`~openglcontext_hill_runner.world.World.heights` by default.
    """

    def __init__(self, game: Game, platform: Any = None, sweep: Sweep | None = None,
                 ground: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> None:
        self.game = game
        self.ground = ground if ground is not None else game.world.heights
        self.camera = FollowCamera(
            platform, offset=(0.0, CAMERA_UP, CAMERA_BACK), pull_back=PULL_BACK_MAX,
            pull_back_speed=MAX_SPEED, look_ahead=SMOOTH_TIME, smooth_time=SMOOTH_TIME,
            sweep=sweep, avoid_radius=AVOID_RADIUS, min_arm=MIN_ARM)
        self.camera.constrain(self._duck)
        self._dt = 0.0
        #: How far the camera has sunk below where it stands in the open, and how fast it is sinking.
        self._sink = 0.0
        self._sinking = 0.0
        #: Metres the jump lifts the view this frame, and how far down the hill the runner is drawn.
        self._lift = 0.0
        self._drawn = game.runner.distance

    def advance(self, dt: float) -> None:
        """Move the camera on ``dt`` seconds: the point to look at, the glide to it and the rule.

        The camera follows the runner where the frame draws it (:attr:`Runner.drawn
        <openglcontext_hill_runner.runner.Runner.drawn>`), so the figure keeps its place in the
        picture whatever the frame rate. The lift of a jump is added to the camera after the glide,
        so the view rises and falls with the jump as it happens. The runner is the camera's subject:
        the arm is kept clear from the camera to the runner, so a log or a bough the runner is
        about to pass, between it and the point looked at, does not pull the camera in.
        """
        runner = self.game.runner
        x, d, height = runner.drawn
        ahead = d + LOOK_AHEAD
        along = runner.course.lane_x(runner.lane, ahead) - runner.course.lane_x(runner.lane, d)
        across = (runner.course.lane_x(runner.lane, ahead + 1.0)
                  - runner.course.lane_x(runner.lane, ahead)) * runner.speed
        fall = float(c.ground_height(ahead + 1.0) - c.ground_height(ahead)) * runner.speed
        self._dt = dt
        self._lift = JUMP_LIFT * height
        self._drawn = d
        middle = runner.world.ground(x, d) + height + runner.body_height / 2.0
        self.camera.target((x + along, float(c.ground_height(ahead)) + HEIGHT, -ahead),
                           velocity=(across, fall, -runner.speed), subject=(x, middle, -d))
        self.camera.advance(dt, runner.speed)

    def apply(self) -> None:
        """Put the camera where it is on the platform."""
        self.camera.apply()

    def heading(self) -> float:
        """Which way the runner's path runs, in radians turned to the right of straight down the hill."""
        runner = self.game.runner
        course, d = runner.course, self._drawn
        return math.atan((course.lane_x(runner.lane, d + HEADING_AHEAD)
                          - course.lane_x(runner.lane, d)) / HEADING_AHEAD)

    def sunk(self) -> float:
        """How far the camera has sunk under a ceiling, from 0 in the open to 1 at SIDE_SINKING
        metres down."""
        return min(1.0, max(0.0, self._sink / SIDE_SINKING))

    # -- the rule the caves add --
    def _duck(self, eye: np.ndarray, look: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The camera behind the runner along its path, as low as the roof over it needs, and
        stepped aside once it has sunk; both are lifted by the jump."""
        lift = np.array([0.0, self._lift, 0.0])
        eye, look = eye + lift, look + lift
        arm = eye - look
        back = math.hypot(float(arm[0]), float(arm[2]))
        turn = self.heading()
        horizontal = np.array([-back * math.sin(turn), 0.0, back * math.cos(turn)])
        open_air = float(arm[1])
        camera = float(look[2]) + float(horizontal[2])
        speed = self.game.runner.speed
        wanted, limit = self._room(float(look[1]), -camera, open_air,
                                   max(AHEAD_OF_CAMERA, speed * LEAD_TIME))
        floor = self._floor_under(float(look[0] + horizontal[0]), camera) + FLOOR_CLEARANCE - float(look[1])
        self._glide(open_air - max(wanted, floor), open_air - limit, open_air - floor)
        sunk = self.sunk()
        side = np.array([SIDE_STEP + LOOK_ASIDE, 0.0, 0.0]) * sunk
        looking = look - np.array([LOOK_ASIDE, 0.0, 0.0]) * sunk
        return looking + horizontal + side + np.array([0.0, open_air - self._sink, 0.0]), looking

    def _room(self, looking_at: float, camera_at: float, open_air: float,
              reach: float) -> tuple[float, float]:
        """How far above ``looking_at`` the camera may stand, for the ceiling from the camera, at
        ``camera_at`` metres down the hill, to ``reach`` metres past it and to
        :data:`AHEAD_OF_CAMERA` metres past it: as high as it likes in the open, and under a
        ceiling clear of the lowest of it. Both reaches are sampled in one call, and none where no
        cave comes within ``reach``."""
        course = self.game.runner.course
        if course.open_between(camera_at, camera_at + max(reach, AHEAD_OF_CAMERA)):
            return open_air, open_air
        near = camera_at + np.linspace(0.0, AHEAD_OF_CAMERA, 9)
        far = camera_at + np.linspace(0.0, reach, max(9, int(reach / 0.5) + 1))
        spots = np.concatenate((far, near))
        lowest = np.asarray(c.ground_height(spots)) + np.asarray(course.ceiling(spots))

        def room(under: np.ndarray) -> float:
            least = float(under.min())
            if not math.isfinite(least):
                return open_air
            return max(0.0, min(open_air, least - CEILING_CLEARANCE - looking_at))

        return room(lowest[:len(far)]), room(lowest[len(far):])

    def _floor_under(self, x: float, z: float) -> float:
        """The highest ground the camera may be over in the next few metres: at ``x`` across the
        hill and ``z`` along it, from a metre behind to FLOOR_AHEAD metres on, and as far to the
        side as it steps."""
        return float(np.max(self.ground(x + _FLOOR_ACROSS, -z + _FLOOR_ALONG)))

    def _glide(self, wanted: float, least: float, most: float) -> None:
        """Move the sink toward ``wanted`` metres, no less than ``least`` and no more than ``most``:
        a critically damped spring, exact for a constant ``wanted``."""
        omega = 2.0 / CEILING_TIME
        x = omega * self._dt
        damping = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x)
        change = self._sink - wanted
        carried = (self._sinking + omega * change) * self._dt
        self._sinking = (self._sinking - omega * carried) * damping
        self._sink = wanted + (change + carried) * damping
        if self._sink < least:
            self._sink, self._sinking = least, max(self._sinking, 0.0)
        if self._sink > most:
            self._sink, self._sinking = most, min(self._sinking, 0.0)

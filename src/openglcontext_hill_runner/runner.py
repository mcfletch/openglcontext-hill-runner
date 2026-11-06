"""The runner: how far it has run, how fast, which path it is on, and its body in the physics world.

It moves down the hill by itself and never slows. The player's commands,
:meth:`Runner.hop`, :meth:`Runner.jump` and :meth:`Runner.slide`, change the
path, the height and the shape of the body.

The rules own where the runner is along the hill and across it: the distance, the speed, the path
it is on and the hop that glides it to the next. The body is the engine's character, a capsule
that stands on the ground, jumps under constant gravity, slides, falls and lies down as the
physics service has it do. The rules run in the character's own step handlers: before each step
they move the place the body should be and give the character the move and the speed that reach
it in the step, through a jump the rise that keeps its feet on the rules' arc over the ground, and
after it they read the landing. Its height above the ground, its shape and
whether it stands on the ground are the rules' to read. The physics service's frame steps the
character with the world; :meth:`Runner.advance` takes one step by hand. No GL, no clock.

A runner wearing a humanoid model falls as a ragdoll (the engine's
:class:`~OpenGLContext.character.ragdoll.CharacterRagdoll`). :meth:`Runner.knock_down` hands the
body to it with the blow of what was hit, and it tumbles down the hill with the speed the runner
had. While it tumbles the rules' place on the hill follows the pelvis, so the camera and the
hill's bodies follow the body; :meth:`Runner.stand_up` stands the capsule where the body lies and
blends the figure into the animation, and :meth:`Runner.get_up` runs on from there.
"""
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from OpenGLContext.physics import CharacterCapabilities, CharacterState
from OpenGLContext.physics.character import Character, CharacterStep

from openglcontext_hill_runner import course as c
from openglcontext_hill_runner.events import Event
from openglcontext_hill_runner.world import World

START_SPEED = 10.0
MAX_SPEED = 24.0
#: Metres per second gained each second, until MAX_SPEED.
ACCELERATION = 0.12
#: Seconds a hop takes to carry the body to the next path.
HOP_TIME = 0.16
GRAVITY = 42.0
JUMP_SPEED = math.sqrt(2.0 * GRAVITY * c.JUMP_PEAK)
JUMP_TIME = 2.0 * JUMP_SPEED / GRAVITY
#: Downward speed of a slide pressed in the air, which brings the runner to the
#: ground to slide there.
FAST_FALL_SPEED = 22.0
SLIDE_TIME = 0.8
#: The last of a slide, in seconds, over which the body rises: the length of the Slide clip's
#: rise. The rules and the animation have the body low until then and rising through it together.
SLIDE_RISE = 0.3
#: Half the width of the capsule, in metres: the half width the rules give the body.
BODY_RADIUS = 0.15
#: The fastest the body is told to go to catch up with the rules' place, in metres a second.
CATCH_UP = 3.0 * MAX_SPEED
#: How far the body leans into a hop at most, in radians, how quickly it eases into the lean and
#: out of it, and how much it leans for each metre a second squared of sideways acceleration: the
#: lean a hop's start asks for at 60 frames a second.
HOP_LEAN = 0.35
LEAN_RATE = 30.0
LEAN_PER_ACCELERATION = HOP_LEAN / (c.LANE_WIDTH / HOP_TIME * 60.0)


@dataclass(frozen=True)
class Blow:
    """What strikes the runner's body as it falls: the bone it lands on, as the ragdoll names it,
    the impulse in newton-seconds, and the upward speed in metres a second the whole body is
    thrown with on top of the speed it ran at."""

    bone: str
    impulse: tuple[float, float, float]
    lift: float = 0.0


def capabilities() -> CharacterCapabilities:
    """What the runner's character can do: jump :data:`~openglcontext_hill_runner.course.JUMP_PEAK`
    high at the full speed it runs at, with no coyote time or buffered jump, as tall as the rules
    say, and as low in a slide. Each move gives its own speed; a crouch allows any speed up to
    :data:`CATCH_UP`."""
    return CharacterCapabilities(
        runSpeed=MAX_SPEED, crouchSpeed=CATCH_UP, jumpHeight=c.JUMP_PEAK, jumpFollowsSlope=True,
        airControl=1.0, standHeight=c.STAND_HEIGHT, crouchHeight=c.SLIDE_HEIGHT,
        radius=BODY_RADIUS, coyoteTime=0.0, jumpBuffer=0.0)


class Runner:
    """The body that runs the course.

    ``world`` is where the body lives; a runner with none runs on level ground in a world of its own.
    """

    def __init__(self, course: c.Course, lane: int = 1, world: World | None = None) -> None:
        self.course = course
        #: The path the runner is on or hopping to.
        self.lane = lane
        #: How far the body is from the middle of its path, across the hill, while a hop
        #: carries it over.
        self.offset = 0.0
        self.distance = 0.0
        self.speed = START_SPEED
        #: A speed to hold, in metres a second, from the first step and after every fall, in place
        #: of the climb from :data:`START_SPEED` to :data:`MAX_SPEED`; None leaves the climb.
        self.pace: float | None = None
        self._slide_left = 0.0
        self._slide_age = 0.0
        self._slide_on_landing = False
        #: Seconds since the jump the body is in left the ground, or None out of a jump.
        self._flight: float | None = None
        self._events: list[Event] = []
        #: Whether the body is knocked down: it does as it is told by nothing.
        self.stunned = False
        self.world = world if world is not None else World.level(GRAVITY)
        #: The engine's character: the capsule the runner is, wearing the model if the world has one.
        self.character: Character = self.world.spawn(
            capabilities(), (self.x, self.world.ground(self.x, 0.0), 0.0), GRAVITY)
        facing = self.character.facing
        if facing is not None:
            facing.reset(math.pi)
            facing.lean, facing.max_lean, facing.lean_rate = (LEAN_PER_ACCELERATION, HOP_LEAN,
                                                              LEAN_RATE)
        #: An exception the rules raised in a step, which :meth:`raise_failure` raises.
        self._failure: Exception | None = None
        self.character.step(0.0)
        self.character.addEventHandler('footstep', function=self._footfall)
        self.character.addEventHandler('before-step', function=self._before_step)
        self.character.addEventHandler('after-step', function=self._after_step)
        self._stand = 0.0
        self._settle()

    def close(self) -> None:
        """Take the body out of the world, and close the world if the runner made it."""
        self.character.remove()
        self.world.close()

    # -- state --
    @property
    def grounded(self) -> bool:
        """Whether the feet are on the ground."""
        return bool(self.character.grounded)

    @property
    def height(self) -> float:
        """Metres the feet are above the ground."""
        if self.character.grounded:
            return 0.0
        feet = float(self.character.position[1])
        return max(0.0, feet - self.world.ground(self.x, self.distance) - self._stand)

    @property
    def drawn(self) -> tuple[float, float, float]:
        """Where the figure is drawn this frame: metres across the hill, metres down it, and the
        height of its feet above the ground.

        The physics frame draws the character between its last two fixed steps
        (:attr:`Character.drawn_position <OpenGLContext.physics.character.Character.drawn_position>`),
        a part step behind the rules' place, which moves on in whole steps. What follows the figure
        on screen, the camera, reads this. A body a ragdoll holds is drawn where the rules follow it.
        """
        if self.tumbling:
            return self.x, self.distance, self.height
        feet = self.character.drawn_position
        x, d = float(feet[0]), -float(feet[2])
        if self.character.grounded:
            return x, d, 0.0
        return x, d, max(0.0, float(feet[1]) - self.world.ground(x, d) - self._stand)

    @property
    def rising(self) -> bool:
        """Whether the body is on its way up in a jump."""
        return bool(self.character.vertical_speed > 0.0)

    @property
    def sliding(self) -> bool:
        """Whether the body is low in a slide."""
        return self._slide_left > 0.0

    @property
    def x(self) -> float:
        """Across the hill, where the body is."""
        return self.course.lane_x(self.lane, self.distance) + self.offset

    @property
    def slide_left(self) -> float:
        """Seconds until the slide ends; a slide pressed again has this much again."""
        return self._slide_left

    @property
    def slide_age(self) -> float:
        """Seconds since the slide began, which pressing it again does not restart."""
        return self._slide_age

    @property
    def body_height(self) -> float:
        """How tall the body is: standing, low in a slide, and rising through the last
        :data:`SLIDE_RISE` of it."""
        return self.character.height

    @property
    def band(self) -> tuple[float, float]:
        """Metres above the ground, bottom and top, that the body fills."""
        return self.height, self.height + self.body_height

    def drain_events(self) -> list[Event]:
        """What the body did since this was last called."""
        events, self._events = self._events, []
        return events

    # -- commands --
    def hop(self, direction: int) -> bool:
        """Move one path left (-1) or right (+1); False if there is none, or a hedge is between
        them, or they are drawn too far apart."""
        if self.stunned:
            return False
        target = self.lane + direction
        if target not in self.course.lanes_at(self.distance):
            return False
        reach = self.distance + self.speed * HOP_TIME
        if self.course.blocks_hop(self.lane, target, self.distance, reach):
            self._events.append(Event.BLOCKED)
            return False
        self._move_to(target)
        self._events.append(Event.HOP)
        return True

    def place(self, distance: float) -> None:
        """Put the body ``distance`` metres down the hill, standing on the ground there."""
        self.distance = distance
        self._flight = None
        self.character.teleport((self.x, self.world.ground(self.x, distance), -distance))
        self._settle()

    @property
    def tumbling(self) -> bool:
        """Whether a ragdoll holds the body: from a fall until :meth:`stand_up`."""
        ragdoll = self.character.ragdoll
        return ragdoll is not None and ragdoll.tumbling

    def knock_down(self, blow: Blow | None = None) -> None:
        """Stop dead on the ground where the rules have the body, whatever it was doing, and stay
        down until :meth:`get_up`.

        A runner that falls as a ragdoll hands its body to it first, moving as it moved and struck
        by ``blow``; the capsule stays where the rules put it.
        """
        ragdoll = self.character.ragdoll
        if ragdoll is not None:
            if blow is None:
                ragdoll.fall()
            else:
                ragdoll.fall(blow.impulse, blow.bone, velocity=np.asarray(
                    self.character.velocity) + (0.0, blow.lift, 0.0))
        self.speed = 0.0
        self._slide_left = 0.0
        self._slide_age = 0.0
        self._slide_on_landing = False
        self.offset = 0.0
        self._events.clear()
        self.stunned = True
        self.place(self.distance)
        self.character.set_move((0.0, 0.0, 0.0))
        self.character.knock_down()

    def stand_up(self, blend: float) -> None:
        """Stand the capsule where the fallen body lies, still down, and blend the figure from the
        body's pose into the animation over ``blend`` seconds. The rules' place on the hill is
        where it stands. A runner no ragdoll holds is already standing where it fell."""
        ragdoll = self.character.ragdoll
        if ragdoll is None or not ragdoll.tumbling:
            return
        feet = ragdoll.recover(blend)
        self._at_body(float(feet[0]), float(feet[2]))
        self._settle()

    def get_up(self) -> None:
        """Stand and run again from :data:`START_SPEED`, or at :attr:`pace`: the speed gained is lost."""
        self.stand_up(0.0)
        self.speed = START_SPEED if self.pace is None else self.pace
        self.stunned = False
        self.character.get_up()

    def _at_body(self, x: float, z: float) -> None:
        """Put the rules' place on the hill at ``x`` across and ``z`` along the world: the
        distance, the nearest path there and how far the body is from its middle."""
        self.distance = -z
        lanes = self.course.lanes_at(self.distance)
        self.lane = min(lanes, key=lambda lane: abs(self.course.lane_x(lane, self.distance) - x))
        self.offset = x - self.course.lane_x(self.lane, self.distance)

    def _move_to(self, lane: int) -> None:
        """Change path without moving the body; the offset is what is left to glide."""
        here = self.x
        self.lane = lane
        self.offset = here - self.course.lane_x(lane, self.distance)

    def jump(self) -> bool:
        """Leave the ground; False in the air."""
        if self.stunned or not self.grounded:
            return False
        self._end_slide()
        if not self.character.jump():
            return False
        self._flight = 0.0
        self._events.append(Event.JUMP)
        return True

    def slide(self) -> bool:
        """Drop low for a moment, or stay low for another moment if already sliding.

        In the air the runner falls at once and slides on landing. A runner who is knocked down
        does nothing.
        """
        if self.stunned:
            return False
        if self.sliding and self.character.extend_slide(SLIDE_TIME):
            # Pressed on: the body stays low and the slide goes on from where it is.
            self._slide_left = SLIDE_TIME
        elif self.grounded:
            self._begin_slide()
            self._events.append(Event.SLIDE)
        else:
            self._flight = None
            self.character.apply_impulse((0.0, -FAST_FALL_SPEED, 0.0))
            self._slide_on_landing = True
        return True

    def _begin_slide(self) -> None:
        self._slide_left = SLIDE_TIME
        self._slide_age = 0.0
        self.character.slide(SLIDE_TIME, SLIDE_RISE, steer=True)

    def _end_slide(self) -> None:
        self._slide_left = 0.0
        self._slide_age = 0.0
        self._slide_on_landing = False
        self.character.end_slide()

    # -- time --
    def advance(self, dt: float) -> None:
        """Take one step of ``dt`` seconds by hand: the rules before it, the character's step and
        the landing after it. The physics service's frame takes the same steps by itself."""
        self.character.step(dt)
        self.raise_failure()

    def raise_failure(self) -> None:
        """Raise the exception the rules raised in a step since this was last called, if any."""
        failure, self._failure = self._failure, None
        if failure is not None:
            raise failure

    def _before_step(self, step: CharacterStep) -> None:
        """Before a step: run faster, further down the hill and through a hop, and tell the
        character the move that follows; a body knocked down is told to stay still."""
        if self._failure is not None:
            return
        try:
            if self.stunned:
                self.character.set_move((0.0, 0.0, 0.0))
            else:
                self._run(step.dt)
        except Exception as error:  # noqa: BLE001 raised again from raise_failure(), outside the step
            self._failure = error

    def _after_step(self, step: CharacterStep) -> None:  # noqa: ARG002 the character's step handler signature
        """After a step: tell of a landing, or settle the body that is down."""
        if self._failure is not None:
            return
        try:
            body = None if self.character.ragdoll is None else self.character.ragdoll.ragdoll
            if body is not None:
                pelvis = body.bones[0].position
                self._at_body(float(pelvis[0]), float(pelvis[2]))
            elif self.stunned:
                self._settle()
            else:
                self._land()
        except Exception as error:  # noqa: BLE001 raised again from raise_failure(), outside the step
            self._failure = error

    def _run(self, dt: float) -> None:
        """The rules of a step of ``dt`` seconds, up to the move they give the character."""
        self.speed = (min(MAX_SPEED, self.speed + ACCELERATION * dt) if self.pace is None
                      else self.pace)
        self.distance += self.speed * dt
        lanes = self.course.lanes_at(self.distance)
        if self.lane not in lanes:
            # The path has joined the trail: carry on in the nearest one.
            self._move_to(min(lanes, key=lambda lane: abs(lane - self.lane)))
        self._glide(dt)
        if self._slide_left > 0.0:
            self._slide_age += dt
        self._slide_left = max(0.0, self._slide_left - dt)
        if self._slide_left == 0.0:
            self._slide_age = 0.0
        self._fly(dt)
        self._follow(dt)

    def _fly(self, dt: float) -> None:
        """Through a jump, give the body the rise that keeps its feet on the rules' arc over the
        ground: :data:`JUMP_SPEED` up, slowed by :data:`GRAVITY`, measured from the ground under
        the place the step reaches. Over a brow or into a hollow the jump is as high and as long
        as on an even slope. Once the arc is back down to the ground the body falls onto it."""
        if self._flight is None:
            return
        flown = self._flight + dt
        if flown >= JUMP_TIME or dt <= 0.0:
            self._flight = None
            return
        self._flight = flown
        arc = JUMP_SPEED * flown - 0.5 * GRAVITY * flown * flown
        wanted = self.world.ground(self.x, self.distance) + self._stand + arc
        # A step of gravity takes vy * dt - g dt^2 / 2 off the height, exactly.
        rise = (wanted - float(self.character.position[1])) / dt + 0.5 * GRAVITY * dt
        self.character.apply_impulse((0.0, rise, 0.0))

    def _glide(self, dt: float) -> None:
        """Carry the body onto the middle of its path, a path's width in HOP_TIME."""
        step = c.LANE_WIDTH / HOP_TIME * dt
        self.offset -= max(-step, min(step, self.offset))

    def _follow(self, dt: float) -> None:
        """Move the character toward the place the rules have the body, at the pace that covers
        the distance in ``dt``, so it arrives as the rules do."""
        character = self.character
        here = character.position
        across, along = self.x - float(here[0]), -self.distance - float(here[2])
        gap = math.hypot(across, along)
        if dt > 0.0 and gap > 1e-9:
            character.set_move((across, 0.0, along), 'run', speed=min(gap / dt, CATCH_UP))
        else:
            character.set_move((0.0, 0.0, 0.0))
        if self._slide_left == 0.0:
            character.end_slide()
            if character.crouching:
                character.set_crouch(False)

    def _land(self) -> None:
        """Tell of a landing, slide at once if the slide was pressed in the air, and note how
        high above the ground the body stands."""
        landing = self.character.landing
        if landing is not None:
            self._flight = None
            self._events.append(Event.LAND)
            if self._slide_on_landing:
                self._slide_on_landing = False
                self._begin_slide()
                self._events.append(Event.SLIDE)
        self._settle()

    def _settle(self) -> None:
        """While the feet are on the ground, end the slide the body has stood up from and remember
        how far above the ground the capsule's base rests."""
        if self.character.grounded:
            if self._slide_left > 0.0 and self.character.motion_state is not CharacterState.SLIDING:
                self._slide_left = self._slide_age = 0.0
            feet = float(self.character.position[1])
            self._stand = feet - self.world.ground(self.x, self.distance)

    def _footfall(self, step: Any) -> None:  # noqa: ARG002 the character's footstep handler signature
        """A foot of the model landed."""
        self._events.append(Event.STEP)

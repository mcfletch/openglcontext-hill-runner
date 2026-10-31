"""A run: the runner on the course, what it collects and what ends it. No GL.

The rules run in the fixed steps the physics service takes the runner's character in, through the
character's step handlers. Before each step the runner moves (the speed, the path, the move it
gives its character), and after it the rules look at where it is: what it takes, what it hits, and
whether it has got up. A step at full speed carries the runner 0.2 m, and an obstacle is under a
metre deep. The service's frame takes the steps: the window's context runs it after ``OnIdle``,
and :meth:`Game.advance` runs it where there is no window.
"""
import enum

from OpenGLContext.physics.character import CharacterStep

from openglcontext_hill_runner import course as c
from openglcontext_hill_runner.events import Event
from openglcontext_hill_runner.runner import GRAVITY, Blow, Runner
from openglcontext_hill_runner.world import World

#: Half the width of the runner's body, and of its depth along the track.
BODY_HALF_WIDTH = 0.15
BODY_HALF_DEPTH = 0.25
#: How far from the middle of its path the runner can reach a coin, and how far
#: along the track, and how much of the coin's height counts.
COIN_REACH = 0.3
COIN_DEPTH = 0.6
#: Forgiveness at the feet: a toe over the top of a log is a clear jump.
FEET_FORGIVENESS = 0.08
#: Metres after a hit in which nothing hits the runner again, so one row of obstacles is one hit.
RECOVERY_DISTANCE = 15.0
#: How far a head may be into a ceiling before it counts, in metres.
HEAD_FORGIVENESS = 0.05
#: Seconds the runner is down after a hit before it runs on: the length of its roll to its feet.
STUMBLE_TIME = 1.3
#: What a continue costs, in coins, and how fast they are counted out: the whole of it in the time
#: the runner takes to get to its feet. A runner with fewer coins than that cannot buy one, keeps
#: what it has, and the run is over.
CONTINUE_COST = 100
PAY_RATE = CONTINUE_COST / STUMBLE_TIME
#: How far short of the obstacle it hit the runner is left standing, in metres.
KNOCKED_BACK = 0.1
#: The last of the time down, in seconds, over which a runner that fell as a ragdoll blends from
#: where its body lies into the animation: the roll the runner plays while down is at its lowest
#: point when this much of the time is left, and rises from there to its feet.
GET_UP_TIME = 0.68
#: What strikes the falling body for each kind of obstacle, newton-seconds up the hill (+z) on the
#: bone named: a log trips the shins and throws the body up (TRIP_LIFT, m/s), so it pitches
#: forward onto the log or over it; a bough, a wall and a ceiling strike higher and throw the
#: body back, and under a bough it slides on down the hill on its back.
TRIP = 45.0
TRIP_LIFT = 3.0
STRIKE = 70.0
BLOWS = {
    c.Kind.LOW: Blow('leftLowerLeg', (0.0, 0.0, TRIP), TRIP_LIFT),
    c.Kind.CREVICE: Blow('leftLowerLeg', (0.0, 0.0, TRIP / 2.0)),
    c.Kind.HIGH: Blow('head', (0.0, 0.0, STRIKE / 2.0)),
    c.Kind.WALL: Blow('chest', (0.0, 0.0, STRIKE)),
}
#: The blow of a head against a ceiling.
CEILING = Blow('head', (0.0, 0.0, STRIKE / 2.0))


class State(enum.Enum):
    """Whether the run is going or has ended."""

    RUNNING = 'running'
    #: Hit, and getting up while the continue is paid for: nothing moves, and nothing can hit the
    #: runner again.
    DOWN = 'down'
    #: A hit that the coins could not pay for.
    CRASHED = 'crashed'


class Game:
    """One run down the hill.

    ``world`` is the physics world the runner's body lives in and whose fixed steps the rules run
    in; a game with none has a world of its own with level ground.
    """

    #: The body that runs the course; a new one for each run.
    runner: Runner

    def __init__(self, course: c.Course, world: World | None = None) -> None:
        self.course = course
        self.world = world if world is not None else World.level(GRAVITY)
        self._heard: list[Event] = []
        self._halted = False
        self._failure: Exception | None = None
        self.restart()

    def close(self) -> None:
        """Take the runner out of the world, and close the world if it is the game's."""
        self.runner.character.remove()
        self.world.close()

    def restart(self) -> None:
        """Back to the start line with nothing collected."""
        if hasattr(self, 'runner'):
            self.runner.character.addEventHandler('after-step', None)
            self.runner.character.remove()
        self.runner = Runner(self.course, world=self.world)
        self.runner.character.addEventHandler('after-step', function=self._after_step)
        self.state = State.RUNNING
        #: Coins in hand: a pickup adds its value, and a hit takes :data:`CONTINUE_COST`.
        self.coins = 0
        self.points = 0
        #: Hits taken, and coins of the continue for the latest still to be paid.
        self.hits = 0
        self.owed = 0
        self._due = 0.0
        #: The obstacle of the latest hit, or None for a head against a ceiling.
        self.crashed_into: c.Obstacle | None = None
        self._last_hit = 0.0
        self._down_for = 0.0
        self._taken: set[tuple[int, int]] = set()
        self._picked: list[c.Coin] = []
        self._halted = False

    @property
    def recovering(self) -> bool:
        """Whether a hit was taken so recently that nothing can hit the runner again."""
        return self.hits > 0 and self.runner.distance < self._last_hit + RECOVERY_DISTANCE

    @property
    def paying(self) -> bool:
        """Whether a continue is being paid for: coins are counting down."""
        return self.owed > 0

    @property
    def meters(self) -> int:
        """Whole metres run."""
        return int(self.runner.distance)

    def taken(self, coin: c.Coin) -> bool:
        """Whether the runner has taken ``coin``."""
        return coin.ident in self._taken

    def drain_picked(self) -> list[c.Coin]:
        """The coins taken since this was last called."""
        picked, self._picked = self._picked, []
        return picked

    def advance(self, dt: float) -> list[Event]:
        """Run the physics service's frame for ``dt`` seconds, where no window runs it; returns
        what happened, in order (:meth:`heard`)."""
        self.world.physics.frame(dt)
        return self.heard()

    def heard(self) -> list[Event]:
        """What happened since this was last called, in order: the rules' events of each step and
        the body's footsteps. Called once a frame, after the service's frame.

        A hit ends the rules for the steps of its frame that are left; they run again from the
        next frame.
        """
        failure, self._failure = self._failure, None
        if failure is not None:
            raise failure
        self.runner.raise_failure()
        heard, self._heard = self._heard + self.runner.drain_events(), []
        self._halted = False
        return heard

    # -- the fixed steps --
    def _after_step(self, step: CharacterStep) -> None:
        """The rules look at where the runner is, after the runner's own handler has moved it."""
        if self._halted or self._failure is not None:
            return
        try:
            self._heard += self._rules(step.dt)
        except Exception as error:  # noqa: BLE001 raised again from heard(), outside the step
            self._failure = error

    def _rules(self, dt: float) -> list[Event]:
        """The rules for one step of ``dt`` seconds."""
        if self.state is State.DOWN:
            return self._get_up(dt)
        heard: list[Event] = []
        if self.state is not State.RUNNING:
            return heard
        heard += self.runner.drain_events()
        heard += self._collect()
        if self._hit():
            self.hits += 1
            hit = self.crashed_into
            blow = CEILING if hit is None else BLOWS[hit.kind]
            self._knock_back()
            self.runner.knock_down(blow)
            if self.coins < CONTINUE_COST:
                self.state = State.CRASHED
                self.runner.character.dead = True
                heard.append(Event.CRASH)
            else:
                self.state = State.DOWN
                self._down_for = STUMBLE_TIME
                self.owed = CONTINUE_COST
                self._due = 0.0
                heard.append(Event.HIT)
            self._halted = True
        return heard

    # -- rules --
    def _get_up(self, dt: float) -> list[Event]:
        """A step of the time down: count out the coins of the continue, and get up when it is paid
        for and the runner has rolled to its feet."""
        heard: list[Event] = []
        if self.owed > 0:
            self._due += PAY_RATE * dt
            taken = min(int(self._due), self.owed)
            self._due -= taken
            self.coins -= taken
            self.owed -= taken
            if self.owed == 0:
                heard.append(Event.PAID)
        self._down_for -= dt
        if self.runner.tumbling and self._down_for <= GET_UP_TIME:
            # The body has come to rest: the runner gets up where it lies, or short of the
            # obstacle it lies on or in, and the recovery is counted from where it stands.
            runner = self.runner
            runner.stand_up(GET_UP_TIME)
            under = self._obstacle_at()
            if under is not None:
                runner.distance = self._short_of(under)
                runner.place(runner.distance)
            self._last_hit = runner.distance
        if self._down_for <= 0.0 and self.owed == 0:
            self.state = State.RUNNING
            self.runner.get_up()
            heard.append(Event.RISE)
        return heard

    def _knock_back(self) -> None:
        """Leave the runner standing just short of the obstacle it hit; the recovery and the
        run that heals are counted from there."""
        hit = self.crashed_into
        if hit is None:
            return
        self.runner.distance = min(self.runner.distance, self._short_of(hit))
        self._last_hit = self.runner.distance

    @staticmethod
    def _short_of(obstacle: c.Obstacle) -> float:
        """How far down the hill the runner stands just short of ``obstacle``."""
        return obstacle.distance - obstacle.depth / 2.0 - BODY_HALF_DEPTH - KNOCKED_BACK

    def _obstacle_at(self) -> c.Obstacle | None:
        """The obstacle the runner's body is in, across the hill and along it, whatever its
        height; None where it is clear of them all."""
        runner = self.runner
        reach = BODY_HALF_DEPTH + max(c.DEPTH.values()) / 2.0
        for obstacle in self.course.obstacles_between(runner.distance - reach,
                                                      runner.distance + reach):
            if abs(obstacle.distance - runner.distance) >= BODY_HALF_DEPTH + obstacle.depth / 2:
                continue
            if any(abs(runner.x - self.course.lane_x(lane, runner.distance))
                   < c.OBSTACLE_HALF_WIDTH + BODY_HALF_WIDTH for lane in obstacle.lanes):
                return obstacle
        return None

    def _hit(self) -> bool:
        """Whether the runner is in an obstacle it cannot be in, or its head is in the ceiling; records
        it if so."""
        if self.recovering:
            return False
        runner = self.runner
        low, high = runner.band
        reach = BODY_HALF_DEPTH + max(c.DEPTH.values()) / 2.0
        for obstacle in self.course.obstacles_between(runner.distance - reach,
                                                      runner.distance + reach):
            if abs(obstacle.distance - runner.distance) >= BODY_HALF_DEPTH + obstacle.depth / 2:
                continue
            if all(abs(runner.x - self.course.lane_x(lane, runner.distance))
                   >= c.OBSTACLE_HALF_WIDTH + BODY_HALF_WIDTH for lane in obstacle.lanes):
                continue
            bottom, top = obstacle.kind.band
            if obstacle.kind is c.Kind.CREVICE:
                # Only a runner clear of the floor crosses a crevice.
                fell = low < c.CREVICE_CLEAR
            else:
                fell = low + FEET_FORGIVENESS < top and high > bottom
            if fell:
                self.crashed_into = obstacle
                self._last_hit = runner.distance
                return True
        if high > float(self.course.ceiling(runner.distance)) - HEAD_FORGIVENESS:
            self.crashed_into = None
            self._last_hit = runner.distance
            return True
        return False

    def _collect(self) -> list[Event]:
        runner = self.runner
        low, high = runner.band
        heard = []
        for coin in self.course.coins_between(runner.distance - COIN_DEPTH,
                                              runner.distance + COIN_DEPTH):
            if coin.ident in self._taken:
                continue
            if abs(runner.x - self.course.lane_x(coin.lane, runner.distance)) >= COIN_REACH:
                continue
            if low < coin.height + c.COIN_HALF_HEIGHT and high > coin.height - c.COIN_HALF_HEIGHT:
                self._taken.add(coin.ident)
                self._picked.append(coin)
                self.coins += coin.value
                self.points += coin.value
                heard.append(Event.JEWEL if coin.value > 1 else Event.COIN)
        return heard

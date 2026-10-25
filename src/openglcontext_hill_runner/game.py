"""A run: the runner on the course, what it collects and what ends it. No GL.

The rules run in the physics world's fixed steps. Before each step the runner moves (its
character, the speed, the path), and after it the rules look at where it is: what it takes, what
it hits, and whether it has got up. A step at full speed carries the runner 0.2 m, and an
obstacle is under a metre deep.
"""
import enum
from typing import Any

from OpenGLContext.physics.callbacks import physics_callback
from OpenGLContext.physics.handlers import Handler

from openglcontext_hill_runner import course as c
from openglcontext_hill_runner.events import Event
from openglcontext_hill_runner.runner import GRAVITY, Runner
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

    def __init__(self, course: c.Course, world: World | None = None) -> None:
        self.course = course
        self.world = world if world is not None else World.level(GRAVITY)
        physics = self.world.physics
        #: The step hooks that run the rules; they end with the game.
        self._hooks: list[Handler | None] = [
            physics.addEventHandler('before-step', function=self._before_step),
            physics.addEventHandler('after-step', function=self._after_step)]
        self._heard: list[Event] = []
        self._halted = False
        self._ticked = 0.0
        self._failure: Exception | None = None
        self.restart()

    def close(self) -> None:
        """Stop the rules, take the runner out of the world, and close the world if it is the game's."""
        for hook in self._hooks:
            if hook is not None:
                hook.cancel()
        self.runner.character.remove()
        self.world.close()

    def restart(self) -> None:
        """Back to the start line with nothing collected."""
        if hasattr(self, 'runner'):
            self.runner.character.remove()
        self.runner = Runner(self.course, world=self.world)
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
        """Run for ``dt`` seconds; returns what happened, in order.

        The world steps the whole fixed steps ``dt`` holds, the rules run in each, and a hit ends
        the rules for the steps of the frame that are left.
        """
        self._heard = []
        self._halted = False
        self._ticked = 0.0
        self.world.advance(dt)
        failure, self._failure = self._failure, None
        if failure is not None:
            raise failure
        self.runner.animate(self._ticked)
        self._heard += self.runner.drain_events()
        return self._heard

    # -- the fixed steps --
    @physics_callback
    def _before_step(self, step: Any) -> None:
        """The runner moves: on its way, or lying where it fell."""
        self._ticked += step.dt
        if self._halted or self._failure is not None:
            return
        try:
            if self.state is State.RUNNING:
                self.runner.advance(step.dt)
            else:
                self.runner.rest(step.dt)
        except Exception as error:  # noqa: BLE001 raised again from advance(), outside the step
            self._failure = error

    @physics_callback
    def _after_step(self, step: Any) -> None:
        """The rules look at where the runner is."""
        if self._halted or self._failure is not None:
            return
        try:
            self._heard += self._rules(step.dt)
        except Exception as error:  # noqa: BLE001 raised again from advance(), outside the step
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
            self._knock_back()
            self.runner.knock_down()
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
        short = hit.distance - hit.depth / 2.0 - BODY_HALF_DEPTH - KNOCKED_BACK
        self.runner.distance = min(self.runner.distance, short)
        self._last_hit = self.runner.distance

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

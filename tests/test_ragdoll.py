"""The runner's fall as a ragdoll: tripped, tumbling down the hill, and back on its feet."""

import importlib.resources as resources

import numpy as np
import pytest
from OpenGLContext.character import CharacterModel

from openglcontext_hill_runner import course as c
from openglcontext_hill_runner import cues
from openglcontext_hill_runner import game as g
from openglcontext_hill_runner import landscape as ls
from openglcontext_hill_runner import session as sess
from openglcontext_hill_runner.runner import MAX_SPEED

FRAME = 1 / 60
#: How far the drawn pelvis may move in one frame at the hand-off and at the blend back, beyond
#: the distance the runner's speed carries it in a frame, in metres.
CONTINUITY = 0.1


@pytest.fixture(scope='module')
def model():
    path = resources.files('openglcontext_hill_runner') / 'assets' / 'runner.glb'
    return CharacterModel.load(str(path))


def session_with(model, obstacles=(), coins=250, seed=1, demo=False):
    """A session on course ``seed`` wearing ``model``, its first chunk holding ``obstacles``."""
    course = c.Course(seed)
    course.chunk(0)
    course._chunks[0] = c.Chunk(0, 0.0, tuple(obstacles), (), ())
    made = sess.Session(ls.Landscape(course), demo=demo, model=model,
                        clips=cues.clip_map(MAX_SPEED))
    made.game.coins = coins
    return made


class Drawn:
    """Where the frames drew the runner's pelvis, in the world, and which part drew it."""

    def __init__(self, session):
        self.session = session
        character = session.game.runner.character
        self.driver = character.ragdoll
        mixer = character.model.mixer
        hips = mixer.rig.slot_of[int(character.model.humanoid.bones['hips'])]
        original = mixer.joint_matrices_from
        self.pelvis: list[np.ndarray] = []

        def record(worlds):
            self.pelvis.append((worlds[hips] @ self.driver.placement())[3, :3].copy())
            return original(worlds)
        mixer.joint_matrices_from = record
        self.states: list[tuple[str, bool, bool]] = []
        self.speeds: list[float] = []

    def step(self):
        runner = self.session.game.runner
        self.speeds.append(runner.speed)
        self.session.step(FRAME)
        self.states.append((self.session.game.state.value, self.driver.tumbling,
                            self.driver.blending))

    def index(self, state):
        return next(i for i, seen in enumerate(self.states) if seen == state)


def run_through_a_hit(model, kind=c.Kind.LOW, frames=60 * 8):
    session = session_with(model, (c.Obstacle(kind, 1, 60.0),))
    drawn = Drawn(session)
    for _ in range(frames):
        drawn.step()
        if session.game.hits and drawn.states[-1] == ('running', False, False):
            break
    return session, drawn


def test_a_runner_that_is_never_tripped_holds_no_ragdoll_and_does_no_ragdoll_work(model):
    session = session_with(model, seed=2, demo=True)
    driver = session.game.runner.character.ragdoll
    assert driver is not None and driver.rig is session.world.ragdoll_rig

    def untouched(*args, **named):
        raise AssertionError('a runner on its feet does no ragdoll work')
    driver.draw = untouched
    driver.rig.bone_poses = untouched
    driver.rig.worlds = untouched
    for _ in range(60 * 10):
        session.step(FRAME)
    assert session.game.hits == 0
    assert session.physics.ragdolls == ()


def test_a_hit_hands_the_body_to_a_ragdoll_then_back_to_the_running_animation(model):
    session, drawn = run_through_a_hit(model)
    order = [state for i, state in enumerate(drawn.states) if i == 0 or state != drawn.states[i - 1]]
    assert order == [('running', False, False), ('down', True, False), ('down', False, True),
                     ('down', False, False), ('running', False, False)]
    assert session.physics.ragdolls == ()
    # The tumble lasts until GET_UP_TIME of the time down is left, the blend that long.
    tumble = drawn.index(('down', False, True)) - drawn.index(('down', True, False))
    blend = drawn.index(('down', False, False)) - drawn.index(('down', False, True))
    assert tumble * FRAME == pytest.approx(g.STUMBLE_TIME - g.GET_UP_TIME, abs=2 * FRAME)
    assert blend * FRAME == pytest.approx(g.GET_UP_TIME, abs=2 * FRAME)


@pytest.mark.parametrize('kind', [c.Kind.LOW, c.Kind.HIGH, c.Kind.WALL, c.Kind.CREVICE])
def test_the_body_does_not_jump_at_the_hand_off_or_at_the_blend_back(model, kind):
    _session, drawn = run_through_a_hit(model, kind)
    pelvis = np.array(drawn.pelvis[-len(drawn.states):])
    moved = np.linalg.norm(np.diff(pelvis, axis=0), axis=1)
    changes = [i for i in range(1, len(drawn.states)) if drawn.states[i] != drawn.states[i - 1]]
    assert len(changes) == 4
    for change in changes:
        reach = max(drawn.speeds[change - 1], drawn.speeds[change]) * FRAME
        assert moved[change - 1] < reach + CONTINUITY, (change, moved[change - 3:change + 3])


def test_tripped_on_open_ground_the_body_tumbles_on_down_the_hill_and_gets_up_there(model):
    # A crevice is a gap in a cave's floor, with nothing in the world to stop the body.
    session, drawn = run_through_a_hit(model, c.Kind.CREVICE)
    pelvis = drawn.pelvis[-len(drawn.states):]
    start = pelvis[drawn.index(('down', True, False))]
    lying = pelvis[drawn.index(('down', False, True)) - 1]
    # Down the hill is -z, and lower.
    assert lying[2] < start[2] - 2.0
    assert lying[1] < start[1] - 0.5
    runner = session.game.runner
    assert runner.distance == pytest.approx(-lying[2], abs=0.6)
    assert -float(runner.character.position[2]) == pytest.approx(runner.distance, abs=0.3)


def test_a_body_that_lies_against_an_obstacle_gets_up_short_of_it(model):
    session, _drawn = run_through_a_hit(model, c.Kind.LOW)
    hit = session.game.crashed_into
    assert hit is not None
    assert session.game.runner.distance <= hit.distance - hit.depth / 2.0


def test_a_crash_leaves_the_body_lying_until_the_run_restarts(model):
    session = session_with(model, (c.Obstacle(c.Kind.LOW, 1, 40.0),), coins=0)
    for _ in range(60 * 6):
        session.step(FRAME)
    assert session.game.state is g.State.CRASHED
    assert len(session.physics.ragdolls) == 1
    assert session.game.runner.tumbling
    session.game.restart()
    assert session.physics.ragdolls == ()
    assert not session.game.runner.character.ragdoll.active


def test_a_runner_with_no_model_falls_as_before():
    course = c.Course(1)
    course.chunk(0)
    course._chunks[0] = c.Chunk(0, 0.0, (c.Obstacle(c.Kind.WALL, 1, 12.0),), (), ())
    session = sess.Session(ls.Landscape(course))
    session.game.coins = 250
    assert session.game.runner.character.ragdoll is None
    for _ in range(60 * 3):
        session.step(FRAME)
    assert session.game.hits == 1 and session.physics.ragdolls == ()

"""A session: one run, advanced a frame at a time, as the window will advance it."""

import importlib.resources as resources
import math

import pytest
from OpenGLContext.character import CharacterModel

from openglcontext_hill_runner import course as c
from openglcontext_hill_runner import cues
from openglcontext_hill_runner import game as g
from openglcontext_hill_runner import landscape as ls
from openglcontext_hill_runner import runner as r
from openglcontext_hill_runner import session as sess
from openglcontext_hill_runner.events import Event
from openglcontext_hill_runner.runner import MAX_SPEED
from openglcontext_hill_runner.session import GAME_OVER_DELAY, MAX_FRAME

FRAME = 1 / 60


def Session(course, demo=False, model=None):
    clips = None if model is None else cues.clip_map(MAX_SPEED)
    return sess.Session(ls.Landscape(course), demo=demo, model=model, clips=clips)


def the_runner():
    path = resources.files('openglcontext_hill_runner') / 'assets' / 'runner.glb'
    return CharacterModel.load(str(path))


def test_a_frame_reports_the_sounds_and_the_events_and_the_camera_looks_down_the_hill():
    session = Session(c.Course(1))
    frame = session.step(FRAME)
    assert session.chase.camera.look[2] < 0
    assert frame.sounds == [] and frame.events == []


def test_a_command_given_between_frames_is_heard_in_the_next():
    session = Session(c.Course(1))
    session.game.runner.jump()
    frame = session.step(FRAME)
    assert [s.name for s in frame.sounds] == ['jump_grunt']
    assert frame.events == [Event.JUMP]


def test_footfalls_are_heard_as_the_runner_runs():
    session = Session(c.Course(1), model=the_runner())
    steps = sum(cues.STEP in [s.name for s in session.step(FRAME).sounds] for _ in range(120))
    assert 4 <= steps <= 12


def test_the_run_is_over_a_moment_after_the_crash():
    world = c.Course(1)
    session = Session(world)
    session.game.runner.distance = 0.0
    walls = tuple(c.Obstacle(c.Kind.WALL, 1, d) for d in (12.0, 50.0, 90.0))
    world.chunk(0)
    world._chunks[0] = c.Chunk(0, 0.0, walls, (), ())
    heard = []
    for _ in range(60 * 30):
        heard += [s.name for s in session.step(FRAME).sounds]
        if session.game.state is g.State.CRASHED:
            break
    assert session.game.hits == 1 and session.game.coins == 0
    assert heard.count('crash') == 1
    assert not session.over
    for _ in range(round(GAME_OVER_DELAY / FRAME) + 2):
        session.step(FRAME)
    assert session.over


def test_a_runner_with_coins_to_pay_for_it_runs_on_after_a_hit():
    world = c.Course(1)
    session = Session(world)
    session.game.runner.distance = 0.0
    session.game.coins = 250
    world.chunk(0)
    world._chunks[0] = c.Chunk(0, 0.0, (c.Obstacle(c.Kind.WALL, 1, 12.0),), (), ())
    for _ in range(60 * 10):
        session.step(FRAME)
    assert session.game.state is g.State.RUNNING and session.game.coins == 150
    assert not session.over


def test_the_demo_pilot_runs_a_course_unaided():
    session = Session(c.Course(2), demo=True)
    for _ in range(60 * 30):
        session.step(FRAME)
    assert session.game.hits == 0
    assert session.game.runner.distance > 200
    assert session.game.coins > 0


def test_without_a_pilot_the_runner_that_does_nothing_eventually_crashes():
    session = Session(c.Course(2))
    for _ in range(60 * 240):
        session.step(FRAME)
        if session.game.state is g.State.CRASHED:
            break
    assert session.game.state is g.State.CRASHED




def test_the_run_is_over_a_moment_after_the_crash():
    world = c.Course(1)
    session = Session(world)
    session.game.runner.distance = 0.0
    walls = tuple(c.Obstacle(c.Kind.WALL, 1, d) for d in (12.0, 50.0, 90.0))
    world.chunk(0)
    world._chunks[0] = c.Chunk(0, 0.0, walls, (), ())
    heard = []
    for _ in range(60 * 30):
        heard += [s.name for s in session.step(FRAME).sounds]
        if session.game.state is g.State.CRASHED:
            break
    assert session.game.hits == 1 and session.game.coins == 0
    assert heard.count('crash') == 1
    assert not session.over
    for _ in range(round(GAME_OVER_DELAY / FRAME) + 2):
        session.step(FRAME)
    assert session.over


def test_a_runner_with_coins_to_pay_for_it_runs_on_after_a_hit():
    world = c.Course(1)
    session = Session(world)
    session.game.runner.distance = 0.0
    session.game.coins = 250
    world.chunk(0)
    world._chunks[0] = c.Chunk(0, 0.0, (c.Obstacle(c.Kind.WALL, 1, 12.0),), (), ())
    for _ in range(60 * 10):
        session.step(FRAME)
    assert session.game.state is g.State.RUNNING and session.game.coins == 150
    assert not session.over


def test_the_demo_pilot_runs_a_course_unaided():
    session = Session(c.Course(2), demo=True)
    for _ in range(60 * 30):
        session.step(FRAME)
    assert session.game.hits == 0
    assert session.game.runner.distance > 200
    assert session.game.coins > 0


def test_without_a_pilot_the_runner_that_does_nothing_eventually_crashes():
    session = Session(c.Course(2))
    for _ in range(60 * 240):
        session.step(FRAME)
        if session.game.state is g.State.CRASHED:
            break
    assert session.game.state is g.State.CRASHED


# -- the runner's body in the world, each frame -------------------------------------------------

def test_the_runner_stands_on_the_land_and_rises_with_a_jump():
    session = Session(c.Course(1))
    land = session.land
    runner = session.game.runner
    for _ in range(3):
        flat = session.step(FRAME)
    feet = runner.character.position
    assert float(feet[1]) == pytest.approx(float(land.footing(runner.x, runner.distance)), abs=0.02)
    assert (float(feet[0]), -float(feet[2])) == pytest.approx((runner.x, runner.distance), abs=0.02)
    runner.jump()
    for _ in range(20):
        session.step(FRAME)
    assert runner.height > 0.3
    assert float(runner.character.position[1]) == pytest.approx(
        float(land.footing(runner.x, runner.distance)) + runner.height, abs=0.05)
    assert flat.events == []


def test_the_runner_faces_where_its_path_goes_and_is_tipped_to_the_slope():
    session = Session(c.Course(5), model=the_runner())
    session.place(700.0)
    for _ in range(90):
        session.step(FRAME)
    runner = session.game.runner
    facing = runner.character.facing
    d = runner.distance
    fall = (c.ground_height(d - 1.0) - c.ground_height(d + 1.0)) / 2.0
    assert abs(facing.heading) > math.pi - 0.4
    assert abs(facing.pitch) == pytest.approx(math.atan(fall), abs=0.08)
    assert runner.character.node is not None


def test_the_runner_leans_into_a_hop_and_stands_straight_otherwise():
    session = Session(c.Course(1), model=the_runner())
    facing = session.game.runner.character.facing
    for _ in range(30):
        session.step(FRAME)
    assert facing.roll == pytest.approx(0.0, abs=0.03)
    session.game.runner.hop(+1)
    rolls = [facing.roll] + [(session.step(FRAME), facing.roll)[1] for _ in range(8)]
    assert max(abs(roll) for roll in rolls) > 0.08
    for _ in range(60):
        session.step(FRAME)
    assert facing.roll == pytest.approx(0.0, abs=0.03)


def test_the_runner_plays_the_clip_for_what_it_is_doing():
    session = Session(c.Course(1), model=the_runner())
    runner = session.game.runner
    character = runner.character
    for _ in range(30):
        session.step(FRAME)
    assert character.settled.role == 'sprint'
    runner.jump()
    session.step(FRAME)
    session.step(FRAME)
    assert character.settled.role == 'jump_up'
    for _ in range(40):
        session.step(FRAME)
    runner.slide()
    session.step(FRAME)
    assert character.settled.role == 'slide'


def test_a_long_gap_between_frames_is_run_as_a_short_one():
    session = Session(c.Course(1))
    frame = session.step(5.0)
    assert frame.dt == MAX_FRAME
    assert session.game.runner.distance == pytest.approx(r.START_SPEED * MAX_FRAME, rel=0.05)


def test_the_pilot_can_be_handed_the_run_and_give_it_back():
    session = Session(c.Course(2))
    assert session.demo is False and session.pilot is None
    session.demo = True
    assert session.demo is True and session.pilot is not None
    pilot = session.pilot
    session.demo = True
    assert session.pilot is pilot                       # asking again does not start another
    for _ in range(600):
        session.step(1 / 60)
    assert session.game.state.name == 'RUNNING' and session.game.runner.distance > 50.0
    session.demo = False
    assert session.demo is False and session.pilot is None


def test_a_run_the_pilot_took_over_part_way_goes_on_without_a_crash():
    session = Session(c.Course(4))
    for _ in range(300):
        session.step(1 / 60)
    session.demo = True
    while session.game.runner.distance < 3000.0 and session.game.state.name == 'RUNNING':
        session.step(1 / 60)
    assert session.game.state.name == 'RUNNING'


def test_the_pilot_does_nothing_while_the_runner_is_down():
    world = c.Course(1)
    session = Session(world, demo=True)
    session.game.state = g.State.DOWN
    session.game._down_for = 5.0
    session.game.runner.knock_down()
    wall = c.Obstacle(c.Kind.WALL, 1, 12.0)
    world.chunk(0)
    world._chunks[0] = c.Chunk(0, 0.0, (wall,), (), ())
    for _ in range(30):
        session.step(FRAME)
    assert session.game.runner.grounded and session.game.runner.lane == 1
    assert session.game.runner.drain_events() == []


def test_a_hit_runner_stays_where_it_fell_in_the_picture_until_it_is_up():
    world = c.Course(1)
    session = Session(world)
    session.game.coins = 250
    wall = c.Obstacle(c.Kind.WALL, 1, 12.0)
    world.chunk(0)
    world._chunks[0] = c.Chunk(0, 0.0, (wall,), (), ())
    character = session.game.runner.character
    while session.game.state is not g.State.DOWN:
        session.step(FRAME)
    session.step(FRAME)
    where = character.position.copy()
    for _ in range(int(g.STUMBLE_TIME * 60) - 6):
        session.step(FRAME)
        assert character.position == pytest.approx(where, abs=0.02)
    while session.game.state is g.State.DOWN:
        session.step(FRAME)
    for _ in range(3):
        session.step(1 / 30)
    assert abs(float(character.position[2]) - float(where[2])) > 0.2


def test_a_runner_over_a_crevice_stands_on_the_lip_and_does_not_follow_the_floor_down():
    world = c.Course(1)
    session = Session(world)
    crevice = next(o for cave in world.caves_between(0.0, 30000.0)
                   for o in world.obstacles_between(cave.start, cave.end)
                   if o.kind is c.Kind.CREVICE)
    runner = session.game.runner
    session.place(crevice.distance - 3.0)
    runner.jump()
    for _ in range(15):
        session.step(FRAME)
    assert session.game.hits == 0
    assert runner.distance == pytest.approx(crevice.distance, abs=0.5)
    assert float(runner.character.position[1]) == pytest.approx(
        float(session.land.footing(runner.x, runner.distance)) + runner.height, abs=0.05)
    assert float(runner.character.position[1]) > float(
        session.land.height(runner.x, runner.distance)) + 2.0
    session.close()


# -- the bodies of the hill follow the run ----------------------------------------------

def test_the_bodies_of_the_hill_follow_the_runner_down_it():
    land = ls.Landscape(c.Course(2))
    session = sess.Session(land, demo=True)
    found = session.bodies
    session.step(FRAME)
    assert found.chunks[0] == 0
    for _ in range(60 * 40):
        session.step(FRAME)
    distance = session.game.runner.distance
    assert distance > 300
    assert c.chunk_index(distance) in found.chunks
    assert min(found.chunks) > 0
    session.close()


def test_a_coin_the_runner_takes_leaves_the_world():
    land = ls.Landscape(c.Course(2))
    session = sess.Session(land, demo=True)
    found = session.bodies
    taken = []
    while not taken and session.game.runner.distance < 1500:
        session.step(FRAME)
        taken = [coin for coin in land.course.coins_between(0.0, session.game.runner.distance)
                 if session.game.taken(coin)]
    assert taken
    assert found.body_of(taken[0]) is None
    ahead = next(coin for coin in land.course.coins_between(session.game.runner.distance,
                                                            session.game.runner.distance + 100.0)
                 if not session.game.taken(coin))
    assert found.body_of(ahead) is not None
    session.close()

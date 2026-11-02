"""The camera behind the runner: the follow camera set for the hill, and the rule the caves add."""
import math

import numpy as np
import pytest

from openglcontext_hill_runner import chase
from openglcontext_hill_runner import course as c
from openglcontext_hill_runner import game as g
from openglcontext_hill_runner import landscape as ls
from openglcontext_hill_runner import runner as r
from openglcontext_hill_runner import scenery as s
from openglcontext_hill_runner import session as sess
from openglcontext_hill_runner import tunnel as tn

FRAME = 1 / 60


class Running:
    """A runner with no rules to stop it, and its world: what the camera follows."""

    def __init__(self, course):
        self.runner = r.Runner(course)
        self.world = self.runner.world


@pytest.fixture
def game():
    return g.Game(c.Course(1))


def hill(x, d):
    """The floor of a game with no hill of its own: the height the course gives its paths."""
    return np.broadcast_to(np.asarray(c.ground_height(d), dtype=float), np.broadcast(x, d).shape)


def follow(game, seconds=0.0, run=True):
    """A camera on ``game``'s runner, after ``seconds`` of the runner running (or standing)."""
    camera = chase.Chase(game, ground=hill)
    camera.advance(0.0)
    for _ in range(round(seconds / FRAME)):
        if run:
            game.runner.advance(FRAME)
        camera.advance(FRAME)
    return camera


def eye_and_look(camera):
    return np.asarray(camera.camera.eye), np.asarray(camera.camera.look)


def test_the_look_point_is_ahead_of_the_runner_and_above_the_ground(game):
    camera = follow(game, 3.0)
    runner = game.runner
    _eye, look = eye_and_look(camera)
    # The follow camera's glide leaves the look point 0.08 m further on than it aims at 10 m/s.
    assert -look[2] == pytest.approx(runner.distance + chase.LOOK_AHEAD, abs=0.1)
    assert look[1] == pytest.approx(float(c.ground_height(runner.distance + chase.LOOK_AHEAD))
                                    + chase.HEIGHT, abs=0.02)


def test_a_hop_moves_the_look_point_across_more_slowly_than_the_runner(game):
    camera = follow(game, 2.0)
    start = eye_and_look(camera)[1][0]
    game.runner.hop(+1)
    for _ in range(6):
        game.runner.advance(FRAME)
        camera.advance(FRAME)
    assert start < eye_and_look(camera)[1][0] < game.runner.x


def test_the_look_point_settles_over_the_new_path(game):
    camera = follow(game, 2.0)
    game.runner.hop(-1)
    for _ in range(120):
        game.runner.advance(FRAME)
        camera.advance(FRAME)
    runner = game.runner
    assert eye_and_look(camera)[1][0] == pytest.approx(
        runner.course.lane_x(0, runner.distance + chase.LOOK_AHEAD), abs=0.05)


def test_a_jump_lifts_the_look_point_by_part_of_the_height(game):
    camera = follow(game, 2.0)
    flat = eye_and_look(camera)[1][1]
    game.runner.jump()
    for _ in range(18):
        game.runner.advance(FRAME)
        camera.advance(FRAME)
    lifted = eye_and_look(camera)[1][1]
    assert 0.0 < lifted - flat < game.runner.height


def test_the_view_stays_over_the_trail_as_it_wanders():
    world = c.Course(5)
    body = Running(world)
    camera = follow(body, 0.0)
    offsets = []
    for _ in range(60 * 40):
        body.runner.advance(FRAME)
        camera.advance(FRAME)
        offsets.append(eye_and_look(camera)[1][0]
                       - world.lane_x(1, body.runner.distance + chase.LOOK_AHEAD))
    assert abs(world.centre(body.runner.distance)) > 1.0
    assert np.abs(offsets).max() < 0.05


def test_the_view_follows_a_runner_along_a_path_that_draws_away():
    world = c.Course(3)
    fork = next(f for f in world.forks_between(0.0, 12000.0) if f.side == 1)
    body = Running(world)
    body.runner.lane = 2
    body.runner.place(fork.start + 1.0)
    camera = follow(body, 0.0)
    body.runner.hop(+1)
    worst = 0.0
    for _ in range(60 * 8):
        body.runner.advance(FRAME)
        camera.advance(FRAME)
        worst = max(worst, abs(eye_and_look(camera)[1][0] - body.runner.x))
    runner = body.runner
    assert runner.x - world.lane_x(2, runner.distance) > 10.0
    assert worst < 1.5
    assert abs(eye_and_look(camera)[1][0]
               - world.lane_x(3, runner.distance + chase.LOOK_AHEAD)) < 0.4


def test_the_view_turns_to_where_the_runners_path_is_going():
    world = c.Course(5)
    body = g.Game(world)
    body.runner.place(700.0)
    camera = chase.Chase(body, ground=hill)
    ahead = world.lane_x(1, 700.0 + chase.HEADING_AHEAD) - world.lane_x(1, 700.0)
    assert ahead != 0.0
    assert math.copysign(1.0, camera.heading()) == math.copysign(1.0, ahead)
    assert camera.heading() == pytest.approx(math.atan(ahead / chase.HEADING_AHEAD))


def test_the_view_turns_further_on_a_path_that_is_drawing_away():
    world = c.Course(3)
    fork = next(f for f in world.forks_between(0.0, 12000.0) if f.side == 1)
    body = g.Game(world)
    body.runner.lane = 3
    body.runner.place(fork.start + 60.0)
    assert chase.Chase(body, ground=hill).heading() > 0.15


def test_the_camera_stands_back_from_the_look_point_along_the_runners_path_and_further_at_speed(game):
    game.runner.place(700.0)
    camera = follow(game, 3.0)
    runner = game.runner
    eye, look = eye_and_look(camera)
    turn = camera.heading()
    scale = camera.camera.distance_scale
    assert scale > 1.0
    assert (eye - look) == pytest.approx(
        np.array([-chase.CAMERA_BACK * math.sin(turn), chase.CAMERA_UP,
                  chase.CAMERA_BACK * math.cos(turn)]) * scale, abs=1e-6)
    assert runner.speed > 10.0


def test_the_camera_is_pulled_in_to_what_the_arm_meets_behind_the_runner(game):
    swept = []

    def sweep(origin, direction, distance, radius):
        swept.append((np.array(origin), np.array(direction), distance, radius))
        return 1.5

    camera = chase.Chase(game, sweep=sweep, ground=hill)
    camera.advance(0.0)
    for _ in range(60):
        camera.advance(FRAME)
    eye, look = eye_and_look(camera)
    origin, direction, _distance, radius = swept[-1]
    assert radius == chase.AVOID_RADIUS
    # The sweep starts where the arm passes the runner, and the camera stands where it met something.
    runner = game.runner
    assert -origin[2] == pytest.approx(runner.distance, abs=0.6)
    assert eye == pytest.approx(origin + direction * 1.5, abs=0.05)
    assert -eye[2] < runner.distance - 0.5


# -- under a ceiling --------------------------------------------------------------------

def low_and_high_places(world):
    cave = world.caves_between(0.0, 60000.0)[0]
    d = np.linspace(cave.start + 20.0, cave.end - 60.0, 400)
    roof = np.asarray(world.ceiling(d))
    return float(d[roof.argmin()]), float(d[roof.argmax()])


def settled_at(world, distance, frames=300):
    body = g.Game(world)
    body.runner.place(distance)
    camera = follow(body, 0.0)
    for _ in range(frames):
        camera.advance(FRAME)
    return body, camera


def test_in_the_open_the_camera_stands_where_it_always_has(game):
    game.runner.place(200.0)
    camera = follow(game, 2.0)
    eye, look = eye_and_look(camera)
    assert eye[1] - look[1] == pytest.approx(chase.CAMERA_UP * camera.camera.distance_scale)
    assert camera.sunk() == 0.0


def test_in_the_open_the_camera_reads_no_ceiling(game, monkeypatch):
    game.runner.place(200.0)
    camera = follow(game, 0.5)
    asked = []
    course = game.runner.course
    monkeypatch.setattr(course, 'ceiling', lambda d: asked.append(d) or np.inf)
    camera.advance(FRAME)
    assert asked == []


def test_the_camera_stays_below_a_low_ceiling_and_above_the_floor_beneath_it():
    world = c.Course(1)
    low, _high = low_and_high_places(world)
    body, camera = settled_at(world, low)
    eye, look = eye_and_look(camera)
    near = low + chase.LOOK_AHEAD - chase.CAMERA_BACK + np.linspace(0.0, chase.AHEAD_OF_CAMERA, 6)
    roof = min(float(c.ground_height(d)) + float(world.ceiling(d)) for d in near)
    assert eye[1] < roof - chase.CEILING_CLEARANCE + 0.05
    under = max(float(c.ground_height(-eye[2] + along)) for along in (-1.0, 0.0, chase.FLOOR_AHEAD))
    assert eye[1] >= under + chase.FLOOR_CLEARANCE - 0.01


def test_under_a_high_ceiling_the_camera_is_where_it_is_in_the_open():
    world = c.Course(1)
    _low, high = low_and_high_places(world)
    _body, camera = settled_at(world, high)
    eye, look = eye_and_look(camera)
    assert eye[1] - look[1] == pytest.approx(chase.CAMERA_UP * camera.camera.distance_scale)


def test_the_camera_is_never_through_the_ceiling_and_glides_down_and_up():
    world = c.Course(1)
    cave = world.caves_between(0.0, 60000.0)[0]
    body = g.Game(world)
    body.runner.place(cave.start - 30.0)
    body.runner.speed = 24.0
    camera = follow(body, 0.0)
    ups = []
    while body.runner.distance < cave.end + 30.0:
        body.runner.place(body.runner.distance + 24.0 / 60)
        camera.advance(FRAME)
        eye, look = eye_and_look(camera)
        near = body.runner.distance + chase.LOOK_AHEAD - chase.CAMERA_BACK + np.linspace(
            0.0, chase.AHEAD_OF_CAMERA, 6)
        roof = min(float(c.ground_height(d)) + float(world.ceiling(d)) for d in near)
        assert eye[1] < roof - chase.CEILING_CLEARANCE + 0.1 or eye[1] - look[1] <= 0.1
        ups.append(eye[1] - look[1])
    steps = np.diff(ups) * 60
    assert min(ups) < chase.CAMERA_UP and ups[-1] == pytest.approx(
        chase.CAMERA_UP * camera.camera.distance_scale, abs=0.05)
    assert np.abs(steps).max() < 5.0
    assert np.abs(np.diff(steps)).max() * 60 < 80.0


def test_where_the_camera_is_ducked_it_stands_to_the_right_and_looks_across_to_the_left():
    world = c.Course(1)
    low, _high = low_and_high_places(world)
    body, camera = settled_at(world, low, 120)
    eye, look = eye_and_look(camera)
    path_x = world.lane_x(body.runner.lane, body.runner.distance + chase.LOOK_AHEAD
                          - chase.CAMERA_BACK * math.cos(camera.heading()))
    assert eye[0] - path_x >= 0.8 * chase.SIDE_STEP
    assert look[0] < body.runner.x - 0.8 * chase.LOOK_ASIDE
    assert camera.sunk() > 0.8


def test_in_the_open_the_camera_stands_square_behind_the_runner_and_looks_straight_ahead(game):
    game.runner.place(200.0)
    camera = follow(game, 0.0)
    camera.advance(FRAME)
    eye, look = eye_and_look(camera)
    sideways = (eye - look)[0] + chase.CAMERA_BACK * camera.camera.distance_scale * math.sin(camera.heading())
    assert sideways == pytest.approx(0.0, abs=1e-9)


def test_the_camera_comes_back_in_line_as_it_rises_out_of_the_ceiling():
    world = c.Course(1)
    _low, high = low_and_high_places(world)
    _body, camera = settled_at(world, high)
    eye, look = eye_and_look(camera)
    scale = camera.camera.distance_scale
    assert (eye - look)[0] + chase.CAMERA_BACK * scale * math.sin(camera.heading()) == pytest.approx(
        0.0, abs=1e-6)


# -- in a tunnel, with the hill's ground and the tunnel's walls in the physics world --------------

@pytest.mark.parametrize('seed', [1, 2])
def test_the_camera_stays_clear_of_the_floor_and_the_roof_of_the_tunnel(seed):
    land = ls.Landscape(c.Course(seed))
    world = land.course
    cave = world.caves_between(0.0, 60000.0)[0]
    bored = tn.bore(land, cave, lambda: s._fixings(land, cave))
    floor = bored.floor_points
    session = sess.Session(land, demo=True)
    runner = session.game.runner
    session.place(cave.start - 80.0)
    runner.speed = 24.0
    lowest, highest = np.inf, -np.inf
    while runner.distance < cave.end + 20.0:
        runner.speed = max(runner.speed, 24.0)
        session.step(FRAME)
        eye = np.asarray(session.chase.camera.eye)
        if cave.start + 2.0 < -eye[2] < cave.end - 2.0:
            near = np.hypot(floor[:, 0] - eye[0], floor[:, 2] - eye[2]).argmin()
            lowest = min(lowest, eye[1] - floor[near, 1])
            roof = float(c.ground_height(-eye[2])) + float(world.ceiling(-eye[2]))
            highest = max(highest, eye[1] - roof)
    assert lowest >= 0.6
    assert highest < 0.0
    session.close()


@pytest.mark.parametrize('seed', [1, 2, 3])
def test_the_arm_holds_its_length_through_a_tunnel_with_walls_across_the_paths(seed):
    """Boulder walls stand in the paths beside the runner in a tunnel, where the camera has stepped
    to the side: they do not pull the arm in to the runner, which showed as the view jumping
    behind the runner and drifting back out."""
    land = ls.Landscape(c.Course(seed))
    cave = land.course.caves_between(0.0, 60000.0)[0]
    session = sess.Session(land, demo=True)
    runner = session.game.runner
    session.place(cave.start - 80.0)
    runner.speed = 24.0
    arms = []
    while runner.distance < cave.end + 20.0:
        runner.speed = max(runner.speed, 24.0)
        session.step(FRAME)
        camera = session.chase.camera
        arms.append(float(np.linalg.norm(np.asarray(camera.eye) - np.asarray(camera.look))))
    session.close()
    # The sink glides the arm by centimetres a frame; a wall in the arm's way took half of it at once.
    assert np.abs(np.diff(arms)).max() < 0.15


def test_the_camera_comes_in_to_a_wall_it_would_stand_in_and_never_inside_it():
    from OpenGLContext.physics.proxy import Proxy

    land = ls.Landscape(c.Course(1))
    session = sess.Session(land)
    session.place(200.0)
    free = np.asarray(session.chase.camera.eye) - np.asarray(session.chase.camera.look)
    # A wall across the arm, half way out from the runner to the camera.
    feet = np.asarray(session.game.runner.character.position)
    at = (feet + np.asarray(session.chase.camera.eye)) / 2.0
    session.physics.add_static(None, proxy=Proxy.box((20.0, 20.0, 0.2)), translation=tuple(at))
    session.physics.flush()
    for _ in range(60):
        session.chase.advance(FRAME)
    eye = np.asarray(session.chase.camera.eye)
    # The camera stood beyond the wall; it has come in to stand between the wall and the runner.
    assert (np.asarray(session.chase.camera.look) + free)[2] > at[2] > eye[2]
    assert -eye[2] < session.game.runner.distance - chase.MIN_ARM / 2.0
    session.close()

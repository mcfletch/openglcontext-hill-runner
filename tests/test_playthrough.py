"""Jumps and slides played through a session as the window plays them, seen through its camera.

Each run is a :class:`~openglcontext_hill_runner.session.Session` with the window's view platform,
stepped at a frame rate the physics world's 120 steps a second do not divide (30, 60 and 144
frames a second, and 60 with a 20 ms hitch), with the keys pressed between frames as the window
calls them. Each frame the camera is applied to the platform and the runner's figure (its bones,
posed as drawn) and its capsule are projected through the platform's own view and projection: the
runner stays inside the picture, in front of the camera, and moves smoothly across it. The jump's
height and time, the slide's length and the place of the body against the rules' place are held
too.
"""
import importlib.resources as resources
import math
from dataclasses import dataclass, field

import numpy as np
import pytest
from OpenGLContext.character import CharacterModel
from OpenGLContext.move.viewplatform import ViewPlatform

from openglcontext_hill_runner import course as c
from openglcontext_hill_runner import cues
from openglcontext_hill_runner import landscape as ls
from openglcontext_hill_runner import runner as r
from openglcontext_hill_runner import session as sess
from openglcontext_hill_runner.app import FOV
from openglcontext_hill_runner.events import Event

#: The picture's shape: a 16:9 window.
ASPECT = 16 / 9
#: How far inside the edges of the picture the runner stays, as a fraction of its half width and
#: half height.
MARGIN = 0.06
#: The nearest the runner comes to the camera, in metres along its view.
NEAREST = 1.5
#: The fastest the runner's middle moves across the picture, in half heights a second, and the
#: most its speed across the picture changes from one frame to the next, in half heights a second.
#: A jump moves the runner up the picture at about 1.5 half heights a second, and a slide pressed
#: in the air drops it at about 3.
SCREEN_SPEED = 4.0
SCREEN_JUDDER = 5.0
#: Tolerances against the rules: metres of jump height, seconds of air and of slide.
APEX_TOLERANCE = 0.15
AIR_TOLERANCE = 0.05
SLIDE_TOLERANCE = 0.05
#: Where on the drawn capsule its place on screen is followed, in metres above its feet: a point
#: that a slide does not move.
WAIST = 0.3
#: The bones whose drawn places are the runner's figure on screen.
BONES = ('head', 'hips', 'leftHand', 'rightHand', 'leftFoot', 'rightFoot')
FRAME_RATES = {'30 fps': (30.0, None), '60 fps': (60.0, None), '144 fps': (144.0, None),
               '60 fps, 20 ms hitch': (60.0, 0.020)}


@pytest.fixture(scope='module')
def model():
    path = resources.files('openglcontext_hill_runner') / 'assets' / 'runner.glb'
    return CharacterModel.load(str(path))


@pytest.fixture(scope='module')
def places():
    """Where on seed 1's hill the trail is flattest and steepest, and where it bends down most
    sharply (the brow of a swell, which the runner leaves the ground over in a jump)."""
    land = ls.Landscape(c.Course(1))
    d = np.arange(40.0, 1500.0, 0.5)
    x = np.array([land.course.lane_x(1, v) for v in d])
    slope = -np.gradient(np.asarray(land.footing(x, d), dtype=float), d)
    bend = np.gradient(slope, d)
    return {'flat': float(d[np.argmin(slope)]), 'steep': float(d[np.argmax(slope)]),
            'brow': float(d[np.argmax(bend)])}


@dataclass
class Seen:
    """One frame of a run: where the runner was drawn on screen and what it was doing."""

    dt: float
    #: Each projected point's x and y in the picture (-1 to 1 across and up) and its depth in
    #: metres along the camera's view.
    points: np.ndarray
    middle: np.ndarray
    height: float
    grounded: bool
    sliding: bool
    events: list[Event] = field(default_factory=list)
    #: How far the body is from the place the rules have it, in metres.
    astray: float = 0.0
    rising: float = 0.0


def project(platform, world):
    """``world`` points as the platform's view and projection put them in the picture."""
    rows = np.hstack([world, np.ones((len(world), 1))]) @ np.asarray(platform.matrix(), dtype=float)
    return np.column_stack([rows[:, 0] / rows[:, 3], rows[:, 1] / rows[:, 3], rows[:, 3]])


def figure(character):
    """The drawn places of the figure's bones: the model's own space through the nodes that turn
    and place it."""
    model = character.model
    bones = np.array([model.humanoid.position(bone) for bone in BONES])
    matrix = np.identity(4)
    for node in (model.group, character.turn_node, character.node):
        matrix = matrix @ np.asarray(node.localMatrices().data[0], dtype=float)
    return (np.hstack([bones, np.ones((len(bones), 1))]) @ matrix)[:, :3]


def capsule(runner):
    """The corners of the box round the capsule, as drawn: its feet to its top, its width across."""
    character = runner.character
    feet = np.asarray(character.drawn_position, dtype=float)
    radius, tall = character.radius, runner.body_height
    return np.array([feet + (dx, dy, dz) for dx in (-radius, radius) for dy in (0.0, tall)
                     for dz in (-radius, radius)])


def play(model, start, presses, seconds, fps, hitch=None, speed=None, obstacles=(), demo=False,
         lane=1):
    """Run ``seconds`` from ``start`` metres down seed 1's hill at ``fps``, the keys ``presses``
    (``(seconds, 'jump' or 'slide')``) pressed before the frame they fall in; a ``hitch`` of
    seconds is added to the frame the first press falls in. ``obstacles`` stand on the hill and
    nothing else does; None leaves the course as it is, and ``demo`` has the pilot play it. The run
    starts on path ``lane``.
    Returns every frame as :class:`Seen`."""
    course = c.Course(1)
    for index in range(int((start + seconds * 30.0) // c.CHUNK_LENGTH) + 2):
        if obstacles is None:
            break
        chunk = course.chunk(index)
        course._chunks[index] = c.Chunk(index, chunk.start, tuple(
            o for o in obstacles if chunk.start <= o.distance < chunk.start + c.CHUNK_LENGTH),
            (), ())
    platform = ViewPlatform(fieldOfView=FOV, aspect=ASPECT, near=0.3, far=400.0)
    session = sess.Session(ls.Landscape(course), model=model, clips=cues.clip_map(r.MAX_SPEED),
                           platform=platform, demo=demo)
    try:
        runner = session.game.runner
        runner.lane = lane
        if speed is not None:
            runner.speed = speed
        session.place(start)
        frames = int(round(seconds * fps))
        due = {int(round(when * fps)): name for when, name in presses}
        hitched = min(due) if hitch is not None and due else None
        seen = []
        for frame in range(frames):
            if frame in due:
                getattr(runner, due[frame])()
            dt = 1.0 / fps + (hitch if frame == hitched else 0.0)
            step = session.step(dt)
            session.chase.apply()
            character = runner.character
            points = project(platform, np.vstack([figure(character), capsule(runner)]))
            middle = project(platform, np.asarray(
                [character.drawn_position + (0.0, WAIST, 0.0)]))[0]
            here = character.position
            seen.append(Seen(step.dt, points, middle, runner.height, runner.grounded,
                             runner.sliding, step.events,
                             math.hypot(runner.x - here[0], -runner.distance - here[2]),
                             character.vertical_speed))
        return seen
    finally:
        session.close()


def check_in_view(seen):
    """The runner is inside the picture and in front of the camera in every frame, and moves
    smoothly across it."""
    for number, frame in enumerate(seen):
        x, y, depth = frame.points.T
        assert depth.min() > NEAREST, 'frame %d: the runner is %.2f m from the camera' % (
            number, depth.min())
        assert np.abs(x).max() < 1.0 - MARGIN, 'frame %d: the runner is off the side, x %.2f' % (
            number, np.abs(x).max())
        assert y.max() < 1.0 - MARGIN, 'frame %d: the runner is off the top, y %.2f' % (
            number, y.max())
        assert y.min() > MARGIN - 1.0, 'frame %d: the runner is off the bottom, y %.2f' % (
            number, y.min())
    middle = np.array([frame.middle[:2] for frame in seen])
    dt = np.array([frame.dt for frame in seen])
    speed = np.diff(middle, axis=0) / dt[1:, None]
    fastest = np.linalg.norm(speed, axis=1)
    assert fastest.max() < SCREEN_SPEED, 'frame %d: the runner crosses the picture at %.2f a second' % (
        int(fastest.argmax()) + 1, fastest.max())
    judder = np.linalg.norm(np.diff(speed, axis=0), axis=1)
    assert judder.max() < SCREEN_JUDDER, 'frame %d: the runner judders on screen, %.2f a second' % (
        int(judder.argmax()) + 2, judder.max())


def air(seen):
    """The highest the feet rise, the seconds of each jump in the air, and the jumps."""
    times, flying = [], None
    for frame in seen:
        if not frame.grounded:
            flying = (flying or 0.0) + frame.dt
        elif flying is not None:
            times.append(flying)
            flying = None
    return max(frame.height for frame in seen), times


def check_on_the_rules(seen):
    """The body is where the rules have it in every frame it is on its feet."""
    astray = max(frame.astray for frame in seen)
    assert astray < 0.1, 'the body strays %.2f m from the rules' % astray


JUMPS = {
    'standing': ('flat', r.START_SPEED),
    'running': ('flat', r.MAX_SPEED),
    'slope': ('steep', r.MAX_SPEED),
    'ledge': ('brow', r.MAX_SPEED),
}


@pytest.mark.parametrize('rate', FRAME_RATES)
@pytest.mark.parametrize('kind', JUMPS)
def test_a_jump_rises_as_high_as_the_rules_say_and_stays_in_view(model, places, kind, rate):
    where, speed = JUMPS[kind]
    fps, hitch = FRAME_RATES[rate]
    seen = play(model, places[where] - speed * 0.5, [(0.5, 'jump')], 1.5, fps, hitch, speed)
    check_in_view(seen)
    check_on_the_rules(seen)
    apex, flights = air(seen)
    assert len(flights) == 1
    assert apex == pytest.approx(c.JUMP_PEAK, abs=APEX_TOLERANCE)
    assert flights[0] == pytest.approx(r.JUMP_TIME, abs=AIR_TOLERANCE)
    assert sum(Event.JUMP in frame.events for frame in seen) == 1


SLIDES = {'flat': 'flat', 'slope': 'steep'}


@pytest.mark.parametrize('rate', FRAME_RATES)
@pytest.mark.parametrize('kind', SLIDES)
def test_a_slide_passes_under_a_bough_and_stays_in_view(model, places, kind, rate):
    fps, hitch = FRAME_RATES[rate]
    start = places[SLIDES[kind]] - r.MAX_SPEED * 0.5
    bough = c.Obstacle(c.Kind.HIGH, 1, start + r.MAX_SPEED * 0.8)
    seen = play(model, start, [(0.5, 'slide')], 1.6, fps, hitch, r.MAX_SPEED, (bough,))
    check_in_view(seen)
    check_on_the_rules(seen)
    low = sum(frame.dt for frame in seen if frame.sliding)
    assert low == pytest.approx(r.SLIDE_TIME, abs=SLIDE_TOLERANCE)
    assert not any(Event.HIT in frame.events for frame in seen)
    assert seen[-1].grounded and not seen[-1].sliding


@pytest.mark.parametrize('rate', FRAME_RATES)
def test_jumps_and_slides_one_after_another_are_each_heard_once_and_stay_in_view(
        model, places, rate):
    fps, hitch = FRAME_RATES[rate]
    jump_ends = 0.4 + r.JUMP_TIME
    presses = [(0.4, 'jump'), (jump_ends + 0.02, 'slide'), (jump_ends + 0.9, 'jump'),
               (jump_ends + 1.1, 'slide')]
    seen = play(model, places['flat'], presses, 3.0, fps, hitch, r.MAX_SPEED)
    check_in_view(seen)
    events = [event for frame in seen for event in frame.events]
    assert events.count(Event.JUMP) == 2
    assert events.count(Event.SLIDE) == 2
    assert seen[-1].grounded and not seen[-1].sliding


@pytest.mark.parametrize('rate', FRAME_RATES)
def test_a_jump_pressed_as_the_runner_lands_jumps_again_at_the_next_step(model, places, rate):
    fps, hitch = FRAME_RATES[rate]
    # Up held down: the key's repeats ask for a jump thirty times a second.
    presses = [(0.4 + n / 30.0, 'jump') for n in range(36)]
    seen = play(model, places['flat'], presses, 1.8, fps, hitch, r.MAX_SPEED)
    check_in_view(seen)
    _apex, flights = air(seen)
    assert len(flights) >= 2
    landed = [n for n, frame in enumerate(seen) if Event.LAND in frame.events]
    jumped = [n for n, frame in enumerate(seen) if Event.JUMP in frame.events]
    for landing in landed[:-1]:
        later = [n for n in jumped if n >= landing]
        assert later and sum(f.dt for f in seen[landing:later[0]]) <= 1.0 / 30.0 + 1.0 / 120.0


@pytest.mark.parametrize('rate', FRAME_RATES)
def test_a_jump_reaches_the_world_at_the_next_step(model, places, rate):
    fps, hitch = FRAME_RATES[rate]
    for when in (0.5, 0.5 + 1.0 / fps, 0.5 + 2.0 / fps):
        seen = play(model, places['flat'], [(when, 'jump')], 0.7, fps, hitch, r.MAX_SPEED)
        pressed = int(round(when * fps))
        rose = next(n for n, frame in enumerate(seen) if frame.rising > 2.0)
        assert rose >= pressed
        # The first frame that owes a step carries the jump.
        assert sum(frame.dt for frame in seen[pressed:rose]) < 1.0 / 120.0 + 1e-9



@pytest.mark.parametrize('rate', FRAME_RATES)
def test_the_runner_stays_in_view_under_a_bough_and_over_logs_of_a_course(model, rate):
    # Seed 1's third path has a bough across it at 170 m and logs at 216 m and 240 m.
    fps, hitch = FRAME_RATES[rate]
    presses = [(0.5, 'slide'), (2.48, 'jump'), (3.48, 'jump')]
    seen = play(model, 150.0, presses, 4.5, fps, hitch, r.MAX_SPEED, obstacles=None, lane=2)
    events = [event for frame in seen for event in frame.events]
    assert events.count(Event.JUMP) == 2 and events.count(Event.SLIDE) == 1
    assert Event.HIT not in events
    check_in_view(seen)

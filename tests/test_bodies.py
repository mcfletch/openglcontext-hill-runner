"""The hill as bodies in the engine's physics world: ground, barriers, treasure and tunnel walls."""
import math

import numpy as np
import pytest
from OpenGLContext.physics.proxy import Proxy
from OpenGLContext.physics.service import Physics
from OpenGLContext.physics.settings import PhysicsDefinition

from openglcontext_hill_runner import bodies, tiles
from openglcontext_hill_runner import course as c
from openglcontext_hill_runner import landscape as ls

DOWN = (0.0, -1.0, 0.0)
UP = (0.0, 1.0, 0.0)


@pytest.fixture
def physics():
    service = Physics(PhysicsDefinition(mode='inline', tickHz=120, colliders='explicit'))
    yield service
    service.close()


@pytest.fixture(scope='module')
def land():
    return ls.Landscape(c.Course(1))


#: Metres a height read off the ground body may be from its lattice sample. A Jolt world stores
#: a height field's samples as float32 in 16-bit blocks and answers rays in float32: over every
#: lattice point of chunks at 45 m and 270 m below the start, the answers are within 2e-5 and
#: 6e-5 m of the samples. The omi engine answers within 1e-12 m.
SAMPLE = 1e-4


def resident(physics, land, distance, **named):
    """Bodies of ``land`` made for a runner at ``distance``, applied to the world."""
    found = bodies.HillBodies(physics, land, **named)
    found.update(distance)
    physics.flush()
    return found


def first(land, kind, after=0.0):
    return next(o for o in land.course.obstacles_between(after, after + 4000.0) if o.kind is kind)


# -- the land ---------------------------------------------------------------------------

def test_the_landscape_is_a_ground_that_answers_the_footing_at_x_and_minus_distance(land):
    x, d = np.array([0.4, 1.6, 2.9]), np.array([10.0, 250.0, 900.0])
    assert land.sample(x, -d) == pytest.approx(land.footing(x, d), abs=0)


def test_a_ray_dropped_on_the_ground_body_meets_the_footing_under_every_lane(physics, land):
    resident(physics, land, 250.0)
    for d in (230.0, 251.3, 270.0, 300.0):
        for lane in c.TRUNK:
            x = land.course.lane_x(lane, d)
            hit = physics.raycast((x, 50.0, -d), DOWN, 200.0)
            assert hit is not None
            assert hit.point[1] == pytest.approx(float(land.footing(x, d)), abs=0.03)


def test_the_ground_is_exact_at_the_points_of_its_lattice(physics, land):
    resident(physics, land, 250.0)
    for x, d in ((1.5, 260.0), (2.0, 261.5), (0.5, 240.0)):
        hit = physics.raycast((x, 50.0, -d), DOWN, 200.0)
        assert hit.point[1] == pytest.approx(float(land.footing(x, d)), abs=SAMPLE)


def test_the_ground_continues_across_the_joins_between_chunks(physics, land):
    resident(physics, land, 250.0)
    join = 4 * c.CHUNK_LENGTH
    for d in np.linspace(join - 3.0, join + 3.0, 25):
        x = land.course.lane_x(1, float(d))
        hit = physics.raycast((x, 50.0, -float(d)), DOWN, 200.0)
        assert hit is not None, d
        assert hit.point[1] == pytest.approx(float(land.footing(x, float(d))), abs=0.03)


def test_the_footing_of_many_places_is_the_footing_of_each(physics, land):
    """Places in two chunks with bodies and one without, asked in one call."""
    found = resident(physics, land, 300.0)
    d = np.array([299.0, c.CHUNK_LENGTH * 4 + 1.0, c.CHUNK_LENGTH * 5 - 0.25, 1000.0])
    x = np.array([land.course.lane_x(1, float(at)) for at in d]) + np.array([0.0, 0.3, -1.1, 0.2])
    together = found.footing(x, d)
    assert together.shape == (4,)
    assert together.tolist() == pytest.approx([found.footing(float(a), float(b))
                                               for a, b in zip(x, d, strict=True)], abs=1e-12)
    within = found.footing(x[:1] + np.array([0.0, 1.0]), np.array([299.0, 299.5]))
    assert within.tolist() == pytest.approx([found.footing(float(x[0]), 299.0),
                                             found.footing(float(x[0]) + 1.0, 299.5)], abs=1e-12)


def test_the_ground_follows_the_runner_down_the_hill_and_lets_go_of_what_it_has_passed(physics, land):
    found = resident(physics, land, 100.0)
    before = found.chunks
    assert c.chunk_index(100.0) in before
    assert max(before) >= c.chunk_index(100.0 + bodies.AHEAD)
    for d in range(100, 1500, 20):
        found.update(float(d))
    physics.flush()
    assert c.chunk_index(1500.0) in found.chunks
    assert min(found.chunks) >= c.chunk_index(1500.0 - bodies.BEHIND)
    assert len(found.chunks) <= len(before) + 1
    assert physics.raycast((land.course.lane_x(1, 100.0), 0.0, -100.0), DOWN, 5000.0) is None


def test_closing_takes_every_body_out(physics, land):
    found = resident(physics, land, 250.0)
    found.close()
    physics.flush()
    assert found.chunks == []
    assert physics.raycast((land.course.lane_x(1, 250.0), 50.0, -250.0), DOWN, 200.0) is None


# -- barriers -----------------------------------------------------------------------------

@pytest.mark.parametrize('kind', [c.Kind.LOW, c.Kind.WALL])
def test_a_barrier_that_stands_on_the_ground_has_the_top_the_rules_give_it(physics, land, kind):
    thing = first(land, kind)
    resident(physics, land, thing.distance - 20.0)
    x = land.course.lane_x(thing.lane, thing.distance)
    ground = float(land.height(x, thing.distance))
    hit = physics.raycast((x, ground + 10.0, -thing.distance), DOWN, 20.0)
    assert hit.point[1] == pytest.approx(ground + kind.band[1], abs=1e-6)


def test_a_barrier_is_as_deep_as_the_rules_say_and_as_wide_as_the_paths_it_blocks(physics, land):
    thing = next(o for o in land.course.obstacles_between(0.0, 4000.0)
                 if o.kind is c.Kind.LOW and o.span == 2)
    resident(physics, land, thing.distance - 20.0)
    course, d = land.course, thing.distance
    xs = [course.lane_x(lane, d) for lane in thing.lanes]
    x = sum(xs) / 2
    turn = -math.atan((course.lane_x(thing.lane, d + 1.0) - course.lane_x(thing.lane, d - 1.0)) / 2.0)
    along = np.array([math.sin(turn), 0.0, math.cos(turn)])
    athwart = np.array([math.cos(turn), 0.0, -math.sin(turn)])
    middle = np.array([x, float(land.footing(x, d)) + 0.9, -d])
    front = physics.raycast(middle + 1.2 * along, tuple(-along), 5.0)
    assert front.distance == pytest.approx(1.2 - thing.depth / 2, abs=1e-6)
    side = physics.raycast(middle - 3.0 * athwart, tuple(athwart), 8.0)
    assert side.distance == pytest.approx(3.0 - (xs[-1] - xs[0]) / 2 - c.OBSTACLE_HALF_WIDTH, abs=1e-6)


def test_a_gate_leaves_room_to_slide_under_it(physics, land):
    thing = first(land, c.Kind.HIGH)
    resident(physics, land, thing.distance - 20.0)
    x = land.course.lane_x(thing.lane, thing.distance)
    ground = float(land.height(x, thing.distance))
    low = c.Kind.HIGH.band[0]
    through = physics.raycast((x, ground + low * 0.5, -thing.distance + 1.2), (0.0, 0.0, -1.0), 3.0)
    assert through is None
    over = physics.raycast((x, ground + 10.0, -thing.distance), DOWN, 20.0)
    assert over.point[1] == pytest.approx(ground + c.Kind.HIGH.band[1], abs=1e-6)


def test_the_barriers_of_a_chunk_are_made_once_and_gone_with_the_chunk(physics, land):
    thing = first(land, c.Kind.WALL)
    found = resident(physics, land, thing.distance - 20.0)
    assert thing in found.obstacles
    found.update(thing.distance - 20.0)
    assert len([o for o in found.obstacles if o == thing]) == 1
    found.update(thing.distance + 3000.0)
    assert thing not in found.obstacles


def test_a_crevice_is_a_volume_the_runner_enters_and_not_a_wall(physics, land):
    thing = first(land, c.Kind.CREVICE)
    found = resident(physics, land, thing.distance - 20.0)
    x = land.course.lane_x(thing.lane, thing.distance)
    ground = float(land.footing(x, thing.distance))
    assert found.body_of(thing) is not None
    inside = physics.overlap(Proxy.sphere(0.05), (x, ground - 0.5, -thing.distance), triggers=True)
    assert found.body_of(thing) in inside
    assert physics.raycast((x, ground + 3.0, -thing.distance + 2.0), (0.0, 0.0, -1.0), 4.0) is None


# -- treasure -----------------------------------------------------------------------------

def test_a_coin_is_a_trigger_at_the_height_it_hangs(physics, land):
    coin = land.course.chunk(5).coins[0]
    found = resident(physics, land, coin.distance - 30.0)
    x = land.course.lane_x(coin.lane, coin.distance)
    y = float(c.ground_height(coin.distance)) + coin.height
    inside = physics.overlap(Proxy.sphere(0.02), (x, y, -coin.distance), triggers=True)
    assert found.body_of(coin) in inside
    above = physics.overlap(Proxy.sphere(0.02), (x, y + 1.0, -coin.distance), triggers=True)
    assert found.body_of(coin) not in above


def test_a_coin_that_is_taken_leaves_the_world(physics, land):
    coin = land.course.chunk(5).coins[0]
    found = resident(physics, land, coin.distance - 30.0)
    found.took(coin)
    physics.flush()
    x = land.course.lane_x(coin.lane, coin.distance)
    y = float(c.ground_height(coin.distance)) + coin.height
    assert found.body_of(coin) is None
    assert physics.overlap(Proxy.sphere(0.02), (x, y, -coin.distance), triggers=True) == []


def test_a_coin_taken_is_not_made_again_when_its_chunk_comes_round(physics, land):
    coin = land.course.chunk(5).coins[0]
    found = resident(physics, land, coin.distance - 30.0)
    found.took(coin)
    found.update(coin.distance + 3000.0)
    found.update(coin.distance - 30.0)
    assert found.body_of(coin) is None


# -- the tunnel -----------------------------------------------------------------------------

def test_a_cave_roof_stops_a_ray_where_the_course_puts_the_ceiling(physics, land):
    cave = land.course.caves_between(0.0, 30000.0)[0]
    key = c.chunk_index((cave.start + cave.end) / 2)
    maker = tiles.HillTiles(land)
    data = tiles.make_tile(land, key, trees=False)
    assert data.walls is not None
    maker.assemble(key, data)
    d = (key + 0.5) * c.CHUNK_LENGTH
    found = resident(physics, land, d, walls=maker.walls)
    assert key in found.walled
    x = land.course.lane_x(1, d)
    floor = float(land.footing(x, d))
    hit = physics.raycast((x, floor + 0.2, -d), UP, 20.0)
    assert hit is not None
    assert hit.point[1] - floor == pytest.approx(float(land.course.ceiling(d)), abs=0.6)


def test_a_chunk_with_no_cave_has_no_walls():
    land = ls.Landscape(c.Course(1))
    data = tiles.make_tile(land, 2, trees=False)
    assert data.walls is None


def test_the_lattice_is_laid_to_the_half_metre_and_reaches_beyond_every_path_of_its_chunk(land):
    ground = bodies.ChunkGround(land, 7)
    (x0, z0), (x1, z1) = ground.extent
    for lane in c.ALL_LANES:
        for d in np.linspace(7 * c.CHUNK_LENGTH, 8 * c.CHUNK_LENGTH, 9):
            if lane in land.course.lanes_at(float(d)):
                x = land.course.lane_x(lane, float(d))
                assert x0 + bodies.MARGIN - 1e-9 <= x <= x1 - bodies.MARGIN + 1e-9
    assert (x0 / bodies.STEP) == pytest.approx(round(x0 / bodies.STEP))
    assert (z0 / bodies.STEP) == pytest.approx(round(z0 / bodies.STEP))
    assert ground.grid.shape == (round((z1 - z0) / bodies.STEP) + 1, round((x1 - x0) / bodies.STEP) + 1)
    assert not math.isnan(float(ground.grid.sum()))


def test_the_ground_body_is_the_engines_height_field_of_the_lattice(physics, land):
    resident(physics, land, 250.0)
    ground = bodies.ChunkGround(land, c.chunk_index(250.0))
    x, d = ground.x0 + 3.0, 250.0
    hit = physics.raycast((x, 50.0, -d), DOWN, 200.0)
    assert hit.point[1] == pytest.approx(float(ground.sample(x, -d)), abs=SAMPLE)
    assert hit.body.kind == 'static' and hit.body.proxy.kind == 'heightfield'

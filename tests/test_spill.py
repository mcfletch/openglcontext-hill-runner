"""Coins that fly from the runner at a hit: bodies the rules never read."""
import numpy as np
import pytest
from OpenGLContext.physics.service import Physics
from OpenGLContext.physics.settings import PhysicsDefinition
from OpenGLContext.scenegraph.basenodes import Transform

from openglcontext_hill_runner import bodies, spill
from openglcontext_hill_runner import course as c
from openglcontext_hill_runner import landscape as ls

FRAME = 1 / 60


@pytest.fixture
def world():
    land = ls.Landscape(c.Course(1))
    physics = Physics(PhysicsDefinition(mode='inline', tickHz=120, colliders='explicit',
                                        gravity=(0.0, -42.0, 0.0), maxCatchUp=0.1))
    found = bodies.HillBodies(physics, land)
    found.update(250.0)
    yield land, physics
    physics.close()


def run(physics, seconds):
    for _ in range(round(seconds / FRAME)):
        physics.frame(FRAME)


def test_a_hit_scatters_coins_that_fly_up_and_come_down_on_the_ground(world):
    land, physics = world
    group = spill.Spill(physics, node=Transform)
    x, d = land.course.lane_x(1, 250.0), 250.0
    floor = float(land.footing(x, d))
    group.scatter((x, floor + 1.0, -d), now=0.0)
    assert len(group.children) == spill.COINS
    # The slowest launch, UP[0] up, still rises UP[0]**2 / 2g (0.107 m at 42 m/s2)
    # above where it started, whatever the scatter's seed.
    rise = spill.UP[0] ** 2 / (2.0 * 42.0)
    peak = floor + 1.0
    for _ in range(round(0.3 / FRAME)):
        physics.frame(FRAME)
        peak = max(peak, max(float(child.translation[1]) for child in group.children))
    assert peak > floor + 1.0 + 0.9 * rise
    run(physics, 2.5)
    for child in group.children:
        x_, y_, z_ = child.translation
        assert y_ == pytest.approx(float(land.footing(x_, -z_)) + spill.RADIUS, abs=0.1)


def test_the_coins_are_gone_after_their_time_and_their_bodies_with_them(world):
    land, physics = world
    group = spill.Spill(physics, node=Transform)
    group.scatter((land.course.lane_x(1, 250.0), 100.0, -250.0), now=10.0)
    bodies_made = list(group.bodies)
    group.update(10.0 + spill.LIFETIME - 0.1)
    assert len(group.children) == spill.COINS
    group.update(10.0 + spill.LIFETIME + 0.1)
    assert group.children == [] and group.bodies == []
    assert all(not body.alive for body in bodies_made)


def test_a_second_hit_before_the_first_coins_are_gone_keeps_the_count_in_bounds(world):
    land, physics = world
    group = spill.Spill(physics, node=Transform)
    for hit in range(spill.MOST // spill.COINS + 3):
        group.scatter((land.course.lane_x(1, 250.0), 100.0, -250.0), now=float(hit))
    assert len(group.children) == len(group.bodies) <= spill.MOST


def test_the_same_seed_scatters_the_same_way_and_another_does_not():
    where = []
    for seed in (5, 5, 6):
        physics = Physics(PhysicsDefinition(mode='inline', tickHz=120, colliders='explicit',
                                            gravity=(0.0, -42.0, 0.0)))
        group = spill.Spill(physics, node=Transform, seed=seed)
        group.scatter((0.0, 100.0, -250.0), now=0.0)
        run(physics, 0.1)
        where.append([tuple(np.round(child.translation, 5)) for child in group.children])
        group.clear()
        assert group.children == [] and group.bodies == []
        physics.close()
    assert where[0] == where[1] != where[2]

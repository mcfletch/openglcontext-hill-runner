"""The runner's body in the engine's physics world: a jump that is the closed-form one, and a
character that stays where the rules put it."""
import math

import pytest
from OpenGLContext.physics.service import Physics
from OpenGLContext.physics.settings import PhysicsDefinition

from openglcontext_hill_runner import bodies
from openglcontext_hill_runner import course as c
from openglcontext_hill_runner import landscape as ls
from openglcontext_hill_runner import runner as r
from openglcontext_hill_runner import world as w


def closed_form(dt, limit=2.0):
    """The heights above the ground of a jump under constant gravity, a step at a time, and the
    number of the step that lands: the form the rules were written in."""
    height, rise, heights = 0.0, r.JUMP_SPEED, []
    for step in range(1, round(limit / dt)):
        height += rise * dt - 0.5 * r.GRAVITY * dt * dt
        rise -= r.GRAVITY * dt
        if height <= 0.0:
            return heights, step
        heights.append(height)
    raise AssertionError('the jump never ended')


@pytest.mark.parametrize('dt', [1 / 30, 1 / 60, 1 / 120, 1 / 240])
def test_a_jump_is_the_closed_form_arc_to_a_millionth_of_a_metre_at_every_step(dt):
    """The capsule is on the ground once a step ends within the ground probe (5 cm) of it, so it
    lands on the step that closed-form lands on or the one before; every step it is in the air for
    has the closed form's height.

    The world takes a tick a step (``tickHz`` of ``1 / dt``): a Jolt world advances by whole ticks
    of its own rate, so a step shorter than its tick would show the pose of the tick before.
    """
    body = r.Runner(c.Course(1), world=w.World.level(r.GRAVITY, 1.0 / dt))
    expected, lands_on = closed_form(dt)
    assert body.jump()
    seen = []
    for step in range(1, lands_on + 1):  # noqa: B007 the step the loop ends on is read after it
        body.advance(dt)
        if body.grounded:
            break
        seen.append(body.height)
    assert step in (lands_on - 1, lands_on)
    assert len(seen) == step - 1
    assert seen == pytest.approx(expected[:len(seen)], abs=1e-6)
    assert max(seen) == pytest.approx(c.JUMP_PEAK, abs=0.01)
    assert body.height == 0.0


def test_the_jump_lasts_the_time_gravity_gives_it():
    dt = 1 / 120
    body = r.Runner(c.Course(1))
    body.jump()
    steps = 0
    while steps == 0 or not body.grounded:
        body.advance(dt)
        steps += 1
    assert steps * dt == pytest.approx(r.JUMP_TIME, abs=dt)


# -- on the hill ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def hill():
    land = ls.Landscape(c.Course(3))
    physics = Physics(PhysicsDefinition(mode='inline', tickHz=120, colliders='explicit',
                                        gravity=(0.0, -r.GRAVITY, 0.0), maxCatchUp=0.05))
    found = bodies.HillBodies(physics, land)
    yield land, physics, found
    physics.close()


def run_on_the_hill(hill, start, seconds):
    land, physics, found = hill
    found.update(start)
    world = w.World(physics, ground=found.footing)
    body = r.Runner(land.course, world=world)
    body.place(start)
    for _ in range(round(seconds * 120)):
        body.advance(1 / 120)
        found.update(body.distance)
    return body


def test_the_body_stays_where_the_rules_put_it_as_it_runs_down_the_hill(hill):
    body = run_on_the_hill(hill, 300.0, 3.0)
    here = body.character.position
    assert float(here[0]) == pytest.approx(body.x, abs=0.01)
    assert -float(here[2]) == pytest.approx(body.distance, abs=0.02)
    assert body.grounded and body.height == 0.0
    land = hill[0]
    assert float(here[1]) == pytest.approx(float(land.footing(body.x, body.distance)), abs=0.02)
    body.close()


def test_a_jump_down_the_hill_rises_as_high_above_the_ground_as_one_on_the_flat(hill):
    body = run_on_the_hill(hill, 300.0, 2.0)
    peak, steps = 0.0, 0
    assert body.jump()
    while steps == 0 or not body.grounded:
        body.advance(1 / 120)
        hill[2].update(body.distance)
        peak = max(peak, body.height)
        steps += 1
        assert steps < 200
    assert peak == pytest.approx(c.JUMP_PEAK, abs=0.12)
    assert steps / 120 == pytest.approx(r.JUMP_TIME, abs=0.06)
    body.close()


def test_the_body_slides_low_and_rises_on_the_hill_too(hill):
    body = run_on_the_hill(hill, 300.0, 1.0)
    body.slide()
    for _ in range(round(0.4 * 120)):
        body.advance(1 / 120)
    assert body.band == (0.0, c.SLIDE_HEIGHT)
    for _ in range(round(0.5 * 120)):
        body.advance(1 / 120)
    assert body.band == (0.0, c.STAND_HEIGHT)
    assert math.isclose(-float(body.character.position[2]), body.distance, abs_tol=0.03)
    body.close()

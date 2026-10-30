"""What the rules call a hit, and what the shapes in the physics world say about the same moment.

The rules judge a hit from bands, lanes and forgiveness. The runner's capsule and the obstacle's box
are in the physics world too, so the question is whether a shape test gives the same verdicts.
Every hit the rules call has the capsule within reach of the obstacle's body; the passes the rules
forgive have it within reach as often as not, which is why the rules, and not the shapes, say what
a hit is.
"""
import pytest
from OpenGLContext.physics.proxy import Proxy

from openglcontext_hill_runner import course as c
from openglcontext_hill_runner import game as g
from openglcontext_hill_runner import landscape as ls
from openglcontext_hill_runner import session as sess

FRAME = 1 / 60
#: How far from a box the capsule is taken to touch it, in metres: the 0.1 m the rules' body is
#: deeper than the capsule, and a centimetre.
REACH = 0.11


def touching(session, body):
    """Whether the runner's capsule, widened by :data:`REACH`, overlaps ``body``."""
    character = session.game.runner.character
    height = character.height
    probe = Proxy.capsule(max(height - 2.0 * character.radius, 1e-3), character.radius + REACH)
    feet = character.position
    centre = (float(feet[0]), float(feet[1]) + height / 2.0, float(feet[2]))
    found = session.physics.overlap(probe, centre)
    return body in found


def the_hits(seed):
    """The first hit of a run with no one playing: the obstacle the rules hit, and whether the
    capsule was within reach of its body at the step they called it."""
    session = sess.Session(ls.Landscape(c.Course(seed)))
    game = session.game
    seen: list[bool] = []
    knock_back = game._knock_back

    def knock_the_runner_back():
        thing = game.crashed_into
        body = None if thing is None else session.bodies.body_of(thing)
        seen.append(body is not None and touching(session, body))
        knock_back()

    game._knock_back = knock_the_runner_back
    while game.state is g.State.RUNNING and game.runner.distance < 400.0:
        session.step(FRAME)
    thing = game.crashed_into
    session.close()
    return (thing, seen[0]) if seen else None


@pytest.mark.parametrize('seed', range(12))
def test_every_hit_the_rules_call_has_the_capsule_within_reach_of_the_obstacle(seed):
    found = the_hits(seed)
    assert found is not None, 'the run with no one playing reached 400 m without a hit'
    thing, touched = found
    assert thing is not None
    assert touched, 'the rules hit %s and the capsule was never within reach of its body' % (thing,)


def test_a_pilots_passes_have_the_capsule_within_reach_of_the_body_in_only_some_of_them():
    from openglcontext_hill_runner.pilot import Pilot

    passes, touched = 0, 0
    for seed in range(6):
        session = sess.Session(ls.Landscape(c.Course(seed)))
        game = session.game
        pilot = Pilot(game)
        near: dict[c.Obstacle, bool] = {}
        while game.runner.distance < 700.0 and game.state is g.State.RUNNING:
            pilot.drive()
            session.step(FRAME)
            for thing in game.course.obstacles_between(game.runner.distance - 1.5,
                                                       game.runner.distance + 1.5):
                if thing.kind is not c.Kind.CREVICE and game.runner.lane in thing.lanes:
                    body = session.bodies.body_of(thing)
                    near[thing] = near.get(thing, False) or (
                        body is not None and touching(session, body))
        assert game.hits == 0
        passes += len(near)
        touched += sum(near.values())
        session.close()
    assert passes >= 10
    assert touched < passes

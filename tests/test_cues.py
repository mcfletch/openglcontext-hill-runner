"""What the runner looks and sounds like, as a function of what it is doing."""
import importlib.resources as resources

import pytest
from OpenGLContext.character import CharacterModel
from OpenGLContext.character.locomotion import ClipMap, Locomotion, LocomotionInput

from openglcontext_hill_runner import cues
from openglcontext_hill_runner import game as g
from openglcontext_hill_runner.events import Event
from openglcontext_hill_runner.runner import MAX_SPEED, SLIDE_TIME

FRAME = 1 / 60


@pytest.fixture
def model():
    path = resources.files('openglcontext_hill_runner') / 'assets' / 'runner.glb'
    return CharacterModel.load(str(path))


@pytest.fixture
def locomotion(model):
    return Locomotion(cues.clip_map(MAX_SPEED), model)


def settle(locomotion, seconds=FRAME, **state):
    """What the locomotion settles on after ``seconds`` of a runner doing ``state``."""
    settled = None
    for _ in range(max(1, round(seconds / FRAME))):
        settled = locomotion.update(LocomotionInput(**state), FRAME)
    return settled


# -- the clips ----------------------------------------------------------------------------

def test_every_clip_the_game_shows_is_one_the_library_names_for_the_role_it_plays_and_the_figure_has(model):
    library = ClipMap.ual()
    game = cues.clip_map(MAX_SPEED)
    for role in ('run', 'sprint', 'jump_up', 'jump_down', 'fall', 'slide', 'down', 'death'):
        assert game.spec(role).clip == library.spec(role).clip, role
    assert set(game.clips()) == set(cues.CLIPS)
    assert set(cues.CLIPS) <= set(library.clips())
    assert set(cues.CLIPS) <= set(model.clips)
    assert game.missing(model) == ()


def test_the_game_plays_no_clip_for_a_runner_that_stands_still_or_walks():
    game = cues.clip_map(MAX_SPEED)
    assert all(game.spec(role) is None for role in ('idle', 'walk', 'land', 'crouch_idle'))


def test_a_runner_just_off_the_line_jogs_and_one_at_speed_sprints(locomotion):
    jogging = settle(locomotion, speed=5.7, grounded=True)
    assert jogging.role == 'run' and set(jogging.clips) == {'Jog_Fwd_Loop'}
    sprinting = settle(locomotion, speed=20.0, grounded=True)
    assert sprinting.role == 'sprint' and sprinting.clips['Sprint_Loop'] > 0.99


def test_the_stride_quickens_with_speed_through_the_change_of_gait(model):
    cadence = []
    for speed in (6.0, 8.0, 10.0, 13.0, 18.0, 24.0):
        locomotion = Locomotion(cues.clip_map(MAX_SPEED), model)
        settled = settle(locomotion, speed=speed, grounded=True)
        clip = max(settled.clips, key=settled.clips.__getitem__)
        cadence.append(settled.rates[clip] / model.clips[clip].duration)
    assert cadence == sorted(cadence)


def test_the_fastest_the_runner_goes_is_a_rate_the_sprint_can_play_at(locomotion):
    settled = settle(locomotion, speed=MAX_SPEED, grounded=True)
    assert settled.rates['Sprint_Loop'] == pytest.approx(MAX_SPEED / 8.3)


def test_rising_in_a_jump_plays_the_takeoff_once_at_a_pace_that_fits_the_jump_and_then_the_fall(
        model, locomotion):
    rising = settle(locomotion, speed=15.0, grounded=False, state='airborne', vertical_speed=6.0)
    assert rising.role == 'jump_up' and set(rising.clips) == {'Jump_Start'}
    track = model.layer('action').current
    assert not track.loop
    assert model.clips['Jump_Start'].duration / track.speed <= 0.65
    falling = settle(locomotion, speed=15.0, grounded=False, state='airborne', vertical_speed=-3.0)
    assert falling.role == 'jump_down' and set(falling.clips) == {'Jump_Loop'}


def test_a_slide_plays_the_slide_held_at_how_far_through_it_is(model, locomotion):
    for progress in (0.1, 0.4, 0.75):
        settled = settle(locomotion, speed=15.0, grounded=True, state='sliding', slide_progress=progress)
        assert settled.role == 'slide' and settled.progress == pytest.approx(progress)
        track = model.layer('action').current
        assert track.time == pytest.approx(progress * model.clips['Slide'].duration)
    assert model.clips['Slide'].duration == pytest.approx(SLIDE_TIME)


def test_a_runner_who_is_down_rolls_to_its_feet_over_as_long_as_it_is_down(model, locomotion):
    settled = settle(locomotion, grounded=True, state='down')
    assert settled.role == 'down' and set(settled.clips) == {'Roll'}
    track = model.layer('action').current
    assert model.clips['Roll'].duration / track.speed == pytest.approx(g.STUMBLE_TIME, abs=0.05)


def test_a_crash_plays_the_fall_once(model, locomotion):
    settled = settle(locomotion, grounded=True, state='down', dead=True)
    assert settled.role == 'death' and set(settled.clips) == {'Death01'}
    assert not model.layer('action').current.loop


# -- the sounds ---------------------------------------------------------------------------

@pytest.mark.parametrize('event, name', [
    (Event.JUMP, 'jump_grunt'), (Event.SLIDE, 'slide'), (Event.COIN, 'coin'),
    (Event.JEWEL, 'chime'), (Event.CRASH, 'crash'), (Event.HIT, 'crash'),
    (Event.PAID, 'chime'),
])
def test_what_happens_is_heard(event, name):
    assert [sound.name for sound in cues.sounds_for([event])] == [name]


def test_a_jewel_has_a_sound_of_its_own():
    assert cues.sounds_for([Event.JEWEL])[0].name != cues.sounds_for([Event.COIN])[0].name


def test_a_hit_is_softer_than_the_crash_that_ends_the_run_and_a_heal_is_softer_than_a_jewel():
    hit, crash = (cues.sounds_for([e])[0] for e in (Event.HIT, Event.CRASH))
    heal, jewel = (cues.sounds_for([e])[0] for e in (Event.PAID, Event.JEWEL))
    assert hit.gain < crash.gain
    assert heal.gain < jewel.gain and heal.rate < jewel.rate


def test_a_hop_is_a_footfall_and_a_landing_is_a_heavier_one():
    hop, land = (cues.sounds_for([e])[0] for e in (Event.HOP, Event.LAND))
    assert hop.name == land.name == 'footstep'
    assert land.gain > hop.gain


def test_every_sound_named_is_a_file_that_ships():
    import importlib.resources as resources
    audio = resources.files('openglcontext_hill_runner') / 'assets' / 'audio'
    names = {s.name for event in Event for s in cues.sounds_for([event])}
    names |= {cues.MUSIC, cues.STEP}
    for name in names:
        assert (audio / (name + '.ogg')).is_file(), name



def test_a_footstep_event_is_the_footfall_sound(model):
    assert [sound.name for sound in cues.sounds_for([Event.STEP])] == ['footstep']
    assert cues.sounds_for([Event.STEP])[0].gain == cues.FOOTSTEP_GAIN


# -- the feet -----------------------------------------------------------------------------

def test_a_runner_on_the_ground_takes_two_steps_a_cycle_of_the_clip_it_runs_in(model, locomotion):
    taken, rates = 0, []
    for _ in range(60):
        settled = locomotion.update(LocomotionInput(speed=20.0, grounded=True), FRAME)
        taken += len(settled.footsteps)
        rates.append(settled.rates['Sprint_Loop'])
    cycles = sum(rate * FRAME for rate in rates) / model.clips['Sprint_Loop'].duration
    assert taken == pytest.approx(2 * cycles, abs=1.5)


def test_no_steps_are_taken_in_the_air_or_sliding_or_down(locomotion):
    states = ({'grounded': False, 'state': 'airborne', 'vertical_speed': 3.0},
              {'grounded': True, 'state': 'sliding', 'slide_progress': 0.3},
              {'grounded': True, 'state': 'down'})
    for state in states:
        assert not any(locomotion.update(LocomotionInput(speed=15.0, **state), FRAME).footsteps
                       for _ in range(60)), state

"""What the runner sounds and looks like. No GL.

The window hands :func:`sounds_for` the events of a frame and plays what comes back.
:func:`clip_map` says which of the model's clips show the runner's gait and states; the engine's
:class:`~OpenGLContext.character.locomotion.Locomotion` plays them from the character's speed and
state.
"""
from dataclasses import dataclass

from OpenGLContext.character.locomotion import ClipMap, ClipSpec

from openglcontext_hill_runner.events import Event
from openglcontext_hill_runner.game import STUMBLE_TIME

#: The clips of the runner's model that the game shows, as the Universal Animation Library names
#: them. ``ClipMap.ual()`` plays each in a role of its own: the jog and the sprint by speed, the two
#: jump clips in the air, the slide, the roll of a knock-down and the death.
CLIPS = ('Jog_Fwd_Loop', 'Sprint_Loop', 'Jump_Start', 'Jump_Loop', 'Slide', 'Death01', 'Roll')

#: How much faster than authored the takeoff plays, so that its 1.33 seconds fit the half second of
#: a jump; how long the roll to the feet lasts at the pace it was authored at, which the time a
#: knocked-down runner is down fits it to; and how much faster the fall of a crash plays.
TAKEOFF_RATE = 2.4
ROLL_LENGTH = 1.47
DEATH_RATE = 1.6

MUSIC = 'music'
STEP = 'footstep'
#: How hard a footfall sounds.
FOOTSTEP_GAIN = 0.6


@dataclass(frozen=True)
class Sound:
    """A one-shot sound: a file's name without its suffix, how loud, how fast."""

    name: str
    gain: float = 1.0
    rate: float = 1.0


_SOUNDS = {
    Event.JUMP: Sound('jump_grunt', 0.9),
    Event.SLIDE: Sound('slide', 0.8),
    Event.COIN: Sound('coin', 0.7),
    Event.JEWEL: Sound('chime', 0.8),
    Event.CRASH: Sound('crash', 1.0),
    Event.HIT: Sound('crash', 0.7, 1.15),
    Event.PAID: Sound('chime', 0.5, 0.8),
    Event.HOP: Sound(STEP, 0.5),
    Event.LAND: Sound(STEP, 0.9),
    Event.STEP: Sound(STEP, FOOTSTEP_GAIN),
}


def sounds_for(events: list[Event]) -> list[Sound]:
    """The sounds that go with ``events``; an event with none is silent."""
    return [_SOUNDS[event] for event in events if event in _SOUNDS]


def clip_map(top_speed: float) -> ClipMap:
    """The Universal Animation Library's clips for the roles the runner has: the jog and the sprint,
    the takeoff and the fall of a jump, the slide, the roll of a knock-down and the death.

    A looping clip plays at up to the rate that ``top_speed`` metres a second needs of the sprint.
    """
    library = ClipMap.ual()
    sprint = library.spec('sprint')
    down, death = library.spec('down'), library.spec('death')
    jump_up = library.spec('jump_up')
    assert sprint is not None and sprint.speed is not None
    assert down is not None and death is not None and jump_up is not None
    return ClipMap(
        run=library.spec('run'), sprint=sprint,
        jump_up=ClipSpec(jump_up.clip, rate=TAKEOFF_RATE),
        jump_down=library.spec('jump_down'), fall=library.spec('fall'), slide=library.spec('slide'),
        down=ClipSpec(down.clip, rate=ROLL_LENGTH / STUMBLE_TIME),
        death=ClipSpec(death.clip, rate=DEATH_RATE),
        rate_range=(library.rate_range[0], top_speed / sprint.speed))

"""The game's sounds, played through the context's audio.

The engine's :class:`~OpenGLContext.audio.manager.Audio` does the mixing: it holds the
voices, drops the least important when they run out, and muffles its whole output on
request. :class:`Sounds` says which files play, how loud, and which matter most.

``audio`` is the window's ``context.audio``, or any other :class:`Audio`. Where the
player has switched sound off, :class:`Sounds` plays nothing and the game is silent.
"""
import os
from collections.abc import Iterable

from OpenGLContext.audio.manager import Audio, Voice

from openglcontext_hill_runner import content
from openglcontext_hill_runner.cues import MUSIC, Sound

MUSIC_GAIN = 0.35
#: The music is never the voice the mixer gives up when it runs out.
MUSIC_PRIORITY = 1.0
#: How muffled the engine's output is while the game is paused: 0 is clear, 1 is underwater.
PAUSE_MUFFLE = 0.8


class Sounds:
    """Plays one-shot sounds and the looping soundtrack."""

    def __init__(self, audio: Audio) -> None:
        self.audio = audio
        self._music: Voice | None = None

    @staticmethod
    def path(name: str) -> str:
        """The file of a sound's name, in the game's art pack or the checkout's copy of it."""
        return os.path.join(content.assets_directory(), 'audio', name + '.ogg')

    def play(self, sounds: Iterable[Sound]) -> None:
        """Play each of ``sounds`` once."""
        if not self.audio.enabled:
            return
        for sound in sounds:
            self.audio.play(self.path(sound.name), gain=sound.gain, rate=sound.rate)

    def start_music(self) -> None:
        """Start the soundtrack, once; it loops until :meth:`stop`."""
        if self.audio.enabled and self._music is None:
            self._music = self.audio.play(self.path(MUSIC), gain=MUSIC_GAIN, loop=True,
                                          priority=MUSIC_PRIORITY)

    def pause(self, paused: bool) -> None:
        """Muffle everything for a pause screen, or clear it."""
        if self.audio.enabled:
            self.audio.muffle = PAUSE_MUFFLE if paused else 0.0

    def stop(self) -> None:
        """Stop the music."""
        if self._music is not None:
            self._music.stop()
            self._music = None

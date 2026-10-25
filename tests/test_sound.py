"""Sounds: the game's sounds, through the context's audio."""
import logging
import os

import pytest
from OpenGLContext.audio.manager import Audio
from OpenGLContext.audio.settings import AudioSettings
from OpenGLContext.testing.audio import RecordingAudio

from openglcontext_hill_runner import cues
from openglcontext_hill_runner.sound import MUSIC_GAIN, MUSIC_PRIORITY, PAUSE_MUFFLE, Sounds


@pytest.fixture
def audio():
    return RecordingAudio()


@pytest.fixture
def mixer(audio):
    return Sounds(audio)


def test_the_mixer_plays_through_the_audio_it_is_given(mixer, audio):
    assert mixer.audio is audio


def test_a_sound_plays_from_its_file_at_its_gain_and_rate(mixer, audio):
    mixer.play([cues.Sound('coin', 0.7, 1.5)])
    (heard,) = audio.played()
    assert os.fspath(heard.source).endswith('coin.ogg')
    assert (heard.gain, heard.rate, heard.loop) == (pytest.approx(0.7), 1.5, False)


def test_the_files_the_mixer_names_ship_with_the_game(mixer):
    for name in ('coin', 'crash', 'footstep', 'jump_grunt', 'slide', 'music'):
        assert os.path.isfile(mixer.path(name))


def test_the_music_loops_at_its_gain_and_plays_once(mixer, audio):
    mixer.start_music()
    mixer.start_music()
    (music,) = audio.played()
    assert music.loop and os.fspath(music.source).endswith('music.ogg')
    assert music.gain == MUSIC_GAIN


def test_the_music_outranks_every_other_voice(mixer, audio):
    mixer.start_music()
    mixer.play([cues.Sound('coin')])
    music, coin = audio.plays
    assert music.priority == MUSIC_PRIORITY > coin.priority


def test_the_audio_is_muffled_while_the_game_is_paused_and_clear_after(mixer, audio):
    mixer.pause(True)
    assert audio.muffle == PAUSE_MUFFLE
    mixer.pause(False)
    assert audio.muffle == 0.0
    assert [(call.kind, call.value) for call in audio.calls] == [
        ('muffle', PAUSE_MUFFLE), ('muffle', 0.0)]


def test_stopping_stops_the_music(mixer, audio):
    mixer.start_music()
    mixer.stop()
    (music,) = audio.played()
    assert not music.voice.playing
    mixer.stop()


def test_a_game_with_its_sound_switched_off_is_silent_and_logs_nothing(caplog):
    quiet = Sounds(Audio(settings=AudioSettings(enabled=0)))
    with caplog.at_level(logging.WARNING):
        quiet.start_music()
        quiet.play([cues.Sound('coin')])
        quiet.pause(True)
        quiet.stop()
    assert caplog.records == []


def test_every_shipped_sound_plays_on_the_real_engine():
    from omi_audio.device import NullDevice
    from omi_audio.engine import AudioEngine
    engine = AudioEngine(device=NullDevice(), voices=16)
    sounds = Sounds(Audio(engine_factory=lambda: engine))
    sounds.start_music()
    sounds.play([cues.Sound(name) for name in ('coin', 'crash', 'footstep', 'jump_grunt', 'slide')])
    assert engine.mixer.active_voices == 6
    sounds.pause(True)
    assert engine.muffle == PAUSE_MUFFLE

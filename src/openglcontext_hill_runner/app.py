"""The window: draws a :class:`~openglcontext_hill_runner.session.Session`.

The rules, the pilot, the physics world, the runner's body in it and the camera are in the
session and the modules under it. This class builds the scene and feeds the session the keys. The
context's physics frame steps the world and the runner after ``OnIdle``, and a frame hook added
after it applies what the frame says to the mixer, the HUD and the camera. A screen over the game
pauses the physics world.
"""
import contextlib
import math
import os
import sys
from collections.abc import Iterator
from typing import Any

from OpenGLContext import renderoptions
from OpenGLContext.audio.settings import settings_for
from OpenGLContext.character import CharacterModel
from OpenGLContext.context import Context, getCurrentContext
from OpenGLContext.contextdefinition import ContextDefinition
from OpenGLContext.events.systemtime import systemTime
from OpenGLContext.processexit import flush_and_exit
from OpenGLContext.scenegraph.basenodes import (
    Background,
    DirectionalLight,
    Fog,
    sceneGraph,
)
from OpenGLContext.scenegraph.generatedtiles import GeneratedTiles
from OpenGLContext.scenegraph.vegetation.field import NEAR_RADIUS
from OpenGLContext.ui import dialogs, settings
from OpenGLContext.video.commandline import RecordingRequest
from OpenGLContext.video.recorder import RecordingMixin, RecordingUnavailable

from openglcontext_hill_runner import atmosphere, canopy, content, credits, cues, menu, woods
from openglcontext_hill_runner import course as c
from openglcontext_hill_runner.events import Event
from openglcontext_hill_runner.groundcover import CLUMP_REACH, Cover
from openglcontext_hill_runner.hud import RunHud
from openglcontext_hill_runner.landscape import Landscape
from openglcontext_hill_runner.look import make_look
from openglcontext_hill_runner.runner import GRAVITY, MAX_SPEED
from openglcontext_hill_runner.session import MAX_FRAME, Frame, Session
from openglcontext_hill_runner.sound import Sounds
from openglcontext_hill_runner.spill import Spill
from openglcontext_hill_runner.tiles import HillTiles
from openglcontext_hill_runner.treasure import TreasureField
from openglcontext_hill_runner.world import definition

#: How far ahead of the camera the hill is made, in metres.
REACH = 260.0
#: The distance at which the haze hides everything: no further than the tiles are made, so the
#: far edge of the hill, and the trees standing beyond it, are lost in the haze rather than seen.
HAZE_RANGE = REACH
FOV = math.radians(62.0)
#: The sun's direction: from behind the runner and a little to the left, so shadows fall ahead
#: along the trails, and a coin's shadow lies on its own trail.
SUN = canopy.SUN
#: The game's keys, each with the method of the window that answers it.
CONTROLS = {'<left>': '_hop_left', '<right>': '_hop_right', '<up>': '_jump',
            '<down>': '_slide', '<escape>': '_pause'}
#: Metres above the feet that the coins a hit costs fly from.
THROWN_FROM = 1.0
SKY = [(0.26, 0.48, 0.84), (0.55, 0.74, 0.94), (0.84, 0.90, 0.93)]
HAZE = (0.80, 0.87, 0.92)
#: How bright the sun is in the open.
SUN_INTENSITY = 2.4
#: How dark the sun's shadows are, from 0 (none) to 1 (black): dark enough to read as shade, and
#: no darker than lets an obstacle in it be seen.
SHADOW_INTENSITY = 0.65


class RunnerContext(RecordingMixin, Context):
    """The runner game's window.

    With a :attr:`record_request` it records the run to a video file and quits when the video is
    done. The run is held at its start until the recording has its first frame, so the video opens
    on the start of the run and the hill has been made by then.
    """

    windowSystemName = 'glfw'
    #: No free-fly: the chase camera is all that moves the view.
    #: The title names the window and the pictures F2 saves (``Hill-Runner-0001.png``).
    #: Shadows are asked for outright, with a fixed three cascades so the runner's and the
    #: logs' shadows keep their detail whatever the frame rate. Frames wait for the display's
    #: refresh, which leaves the threads that scatter the cover and make the tiles their share
    #: of the interpreter between frames. Shadows are made as far as 0.85 of the radius the near
    #: trees are drawn to and fade out over the last fifth of it, so a tree entering the set
    #: starts with no shadow, and the cascades are fitted to the trees rather than the farthest log.
    #: The game draws textured PBR materials lit by the sun and the environment and none of the
    #: PBR program's optional parts (glass, mirrors, zones, volumes, texture layers), so the
    #: program is compiled without them, which halves the GPU time of the terrain on an Intel UHD 630.
    #: The physics world holds only the bodies the game adds (the hill, in ``HillBodies``), not the
    #: shapes of the scene, steps at 120 steps a second under the runner's gravity, and takes no
    #: frame longer than the game does.
    contextDefinition = ContextDefinition(
        navigation=None, title='Hill Runner', shadows=True, shadowCascades=3,
        shadowDistance=0.85 * NEAR_RADIUS, vsync=True, shaderFeatures='none',
        physics=definition(GRAVITY))

    #: Set by ``run.main`` from the command line.
    seed = 1
    demo = False
    sound = True
    photos = True
    forest = True
    #: How far from the camera the ground cover is drawn as geometry, in metres.
    grass_reach = CLUMP_REACH
    #: Whether the ground cover is scattered by processes of its own, which take no time from the
    #: frame, or by threads, which do.
    scatter_processes = True
    #: How far down the hill a run starts, in metres, and the speed it holds, or None for the
    #: climb from the start speed.
    start_distance = 0.0
    pace: float | None = None
    #: Whether the game opens on the main screen rather than running at once.
    main_menu = False
    #: The video to record the run to, or None to play.
    record_request: RecordingRequest | None = None
    #: The run being played, made by the first ``_start``.
    session: Session

    #: The game opens on its own screen; Alt+F brings up the engine's developer overlay.
    debugOverlayStartsVisible = False

    # -- building ----------------------------------------------------------
    def OnInit(self) -> None:
        """Load the character and the materials, build the scene and start the first run."""
        self.look = make_look(photos=self.photos)
        self.model = CharacterModel.load(os.path.join(content.assets_directory(), 'runner.glb'))
        # The skin takes its pose from the mixer's arrays, and nothing reads a joint's node.
        self.model.mixer.pose_write = 'exposed'
        if not self.sound:
            settings_for(self).enabled = 0
        self.mixer = Sounds(self.audio)
        self.hud = RunHud()
        self.addHUDLayer(self.hud.layer)
        self.treasure = TreasureField(self.look)
        self.spill = Spill(self.physics, node=self.treasure.coin_node)
        # Added after the physics frame, which Spill's use of the service has made.
        self._elapsed: float | None = None
        self._held = False
        self.renderQueue.on_frame(self._after_physics)
        self.woods: woods.Woods | None = None
        self.cover: Cover | None = None
        self.clips = cues.clip_map(MAX_SPEED)
        self.platform.setFrustum(fieldOfView=FOV, near=0.3, far=REACH + 150.0)
        self.terrain: GeneratedTiles | None = None
        self.sg = sceneGraph(children=[])
        self._start(self.seed)
        for key, method in CONTROLS.items():
            self.addEventHandler('keyboard', name=key, state=1, function=getattr(self, method))
        self.mixer.start_music()
        if self.record_request is not None:
            self.setupRecording(self.record_request.path, **self.record_request.options())
        if self.main_menu:
            self._show_main_menu()
        print('\n'.join(credits.startup(self.woods is not None, self.photos)))

    def _plant_the_forest(self, land: Landscape) -> None:
        """Trees and ground cover from the forest demo's art, where it is installed, for ``land``."""
        art = woods.forest_art() if self.forest else None
        if art is None:
            return
        if self.woods is None:
            self.woods = woods.Woods(woods.species(art), land)
        else:
            self.woods.relocate(land)
        if self.cover is None:
            self.cover = Cover(art, land, reach=self.grass_reach,
                               processes=self.scatter_processes)
        else:
            self.cover.relocate(land)
        self.cover.report_to(self.mark)

    def _start(self, seed: int) -> None:
        """Begin a run of the course ``seed`` makes."""
        with self._gl_current():
            if self.terrain is not None:
                self.terrain.dispose()
                self.terrain.shutdown()
            course = c.Course(seed)
            self.land = Landscape(course)
            self._plant_the_forest(self.land)
        tiles = HillTiles(self.land, self.look, trees=self.woods is None)
        self.spill.clear()
        previous: Session | None = getattr(self, 'session', None)
        if previous is not None:
            previous.close()
        rig = None if previous is None else previous.world.ragdoll_rig
        self.session = Session(self.land, demo=self.demo, physics=self.physics, model=self.model,
                               clips=self.clips, walls=tiles.walls, platform=self.platform,
                               ragdoll_rig=rig)
        runner = self.session.game.runner
        runner.pace = self.pace
        if self.pace is not None:
            runner.speed = self.pace
        if self.start_distance:
            self.session.place(course.clear_start(self.start_distance))
        self.terrain = GeneratedTiles(tiles, reach=REACH, fovy=FOV, maker=tiles.maker)
        self._fog = Fog(color=HAZE, visibilityRange=HAZE_RANGE)
        self._sun = DirectionalLight(direction=SUN, color=(1.0, 0.96, 0.88),
                                     intensity=SUN_INTENSITY, shadows=True,
                                     shadowIntensity=SHADOW_INTENSITY)
        self._air: atmosphere.Air | None = None
        self._game_over_shown = False
        self.hud.reset()
        self._last = systemTime()
        self.session.after_frame(0.0)
        self.session.chase.apply()
        self._breathe()
        self.terrain.prime(self._eye(), self._viewport_height())
        self._fill_the_cover()
        self.sg.children = [
            Background(skyColor=SKY, skyAngle=[1.0, 1.5], groundColor=[HAZE]),
            self._fog,
            self._sun,
            self.terrain, self.treasure, self.spill, self.session.game.runner.character.node,
            *([self.woods, *self.cover.nodes] if self.woods and self.cover else []),
        ]
        self.mark('run-started', seed=seed, demo=bool(self.demo))

    @contextlib.contextmanager
    def _gl_current(self) -> Iterator[None]:
        """Run with this context's GL current: as it already is inside a draw or ``OnInit``, and
        as it is not in ``OnIdle`` or an event."""
        if getCurrentContext() is not None:
            yield
            return
        self.setCurrent()
        try:
            yield
        finally:
            self.unsetCurrent()

    def _eye(self) -> Any:
        """Where the camera is, as x, y, z."""
        return self.platform.position[:3]

    def _fill_the_cover(self) -> None:
        """Scatter the ground cover around the start before the first frame.

        After this the scatter runs on the cover's own worker as the runner moves.
        """
        if self.cover is not None:
            self.cover.fill(self._eye())

    def _viewport_height(self) -> float:
        return float(max(1, self.getViewPort()[1]))

    # -- commands ----------------------------------------------------------
    def _hop_left(self, event: Any) -> None:  # noqa: ARG002 OpenGLContext key-event callback signature
        self.session.game.runner.hop(-1)

    def _hop_right(self, event: Any) -> None:  # noqa: ARG002 OpenGLContext key-event callback signature
        self.session.game.runner.hop(+1)

    def _jump(self, event: Any) -> None:  # noqa: ARG002 OpenGLContext key-event callback signature
        self.session.game.runner.jump()

    def _slide(self, event: Any) -> None:  # noqa: ARG002 OpenGLContext key-event callback signature
        self.session.game.runner.slide()

    def _pause(self, event: Any) -> None:  # noqa: ARG002 OpenGLContext key-event callback signature
        if not self.overlays.visible:
            self.pushOverlay(menu.pause_panel(
                on_resume=self._resume, on_restart=self._restart,
                on_settings=self._settings, on_credits=self._credits, on_quit=self.OnQuit,
                on_demo=self._demo, demo=self.session.demo))

    def _show_main_menu(self) -> None:
        self.pushOverlay(menu.main_panel(
            on_play=self._resume, on_demo=self._start_demo, on_settings=self._settings,
            on_credits=self._credits, on_quit=self.OnQuit))

    def _credits(self) -> None:
        self.pushOverlay(dialogs.notice(
            'Credits', credits.text(self.woods is not None, self.photos), columns=64))

    def _settings(self) -> None:
        settings.open_settings(self)

    def _resume(self) -> None:
        self._last = systemTime()

    def _demo(self) -> None:
        """Hand the run to the pilot, or take it back, and carry on."""
        self._play_by(not self.session.demo)

    def _start_demo(self) -> None:
        """Hand the run to the pilot, and carry on."""
        self._play_by(True)

    def _play_by(self, pilot: bool) -> None:
        self.session.demo = pilot
        self.mark('demo', playing=pilot)
        self._resume()

    def _restart(self) -> None:
        self.demo = self.session.demo
        self.seed += 1
        self._start(self.seed)

    # -- the frame ------------------------------------------------------------
    def OnIdle(self, *arguments: Any) -> Any:  # noqa: ARG002 OpenGLContext OnIdle callback signature
        """Give the frame's commands and let the physics frame run, unless a screen is up or the
        recording has not begun."""
        now = systemTime()
        elapsed = min(now - self._last, MAX_FRAME)
        self._last = now
        paused = self.overlays.visible
        self.mixer.pause(paused)
        held = paused or self.awaiting_recording
        if held != self._held:
            self._held = held
            self.physics.enable(not held)
        if paused:
            self._elapsed = None
        else:
            self._elapsed = 0.0 if held else elapsed
            self.session.before_frame()
        self.triggerRedraw(1)
        return 1

    def _after_physics(self) -> None:
        """After the physics frame: show what it did, and the end-of-run screen once it is time."""
        elapsed, self._elapsed = self._elapsed, None
        if elapsed is None:
            return
        self._apply(self.session.after_frame(elapsed), self._last)
        if self.session.over and not self._game_over_shown:
            self._game_over_shown = True
            self.pushOverlay(menu.game_over_panel(
                self.session.game, on_retry=self._restart, on_quit=self.OnQuit))

    def presentFrame(self) -> Any:
        """Offer the finished frame to the recording, then show it.

        A GPU that does not encode the codec asked for ends the program with the reason on standard
        error and a non-zero status; quitting through ``OnQuit`` ends it with status 0.
        """
        try:
            self.tickRecording()
        except RecordingUnavailable as error:
            sys.stderr.write("Not recording: %s\n" % error)
            self.recorder = None
            flush_and_exit(1)
        return super().presentFrame()

    def _apply(self, frame: Frame, now: float) -> None:
        game = self.session.game
        self.mixer.play(frame.sounds)
        if Event.HIT in frame.events or Event.CRASH in frame.events:
            x, y, z = game.runner.character.position
            self.spill.scatter((float(x), float(y) + THROWN_FROM, float(z)), now)
        self.spill.update(now)
        self.treasure.update(game, now)
        self.hud.update(game, frame.events, now)
        self.session.chase.apply()
        self._breathe()
        self._stream()

    def _breathe(self) -> None:
        """Give the sun, the environment light and the fog the air of the place the runner is in:
        bright and hazy in the open, dark and close in a cave."""
        air = atmosphere.air_at(self.land.course, self.session.game.runner.distance, HAZE, HAZE_RANGE)
        if air == self._air:
            return
        self._air = air
        self._sun.intensity = SUN_INTENSITY * air.sun
        self._fog.color = air.fog_colour
        self._fog.visibilityRange = air.fog_range
        definition = renderoptions.definition(self)
        if definition is not None:
            definition.iblIntensity = air.ibl

    def _stream(self) -> None:
        """Make, load and drop tiles with the GL context current: a dropped tile's buffers are deleted here."""
        if self.terrain is None:
            return
        with self._gl_current():
            eye = self._eye()
            self.terrain.update_for_camera(eye, self._viewport_height())
            if self.woods is not None:
                self.woods.update(eye)
            if self.cover is not None:
                self.cover.update(eye)

    def OnQuit(self, event: Any = None) -> None:
        """Stop the music and the workers, then close the window."""
        self.mixer.stop()
        if self.cover is not None:
            self.cover.shutdown()
        if self.woods is not None:
            self.woods.shutdown()
        if self.terrain is not None:
            self.terrain.shutdown()
        super().OnQuit(event)

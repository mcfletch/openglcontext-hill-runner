# Hill runner

## Done

- Engine: `GeneratedTiles` with a per-tile `origin`, `VegetationField.replant` and empty forests,
  `GroundCover` on any `Ground` with `relocate` and `dispose`, and `surfaces.merge([])` (see openglcontext
  `plans/GENERATED-TILES.md`).
- The woods' cards take `TreeSpecies.fitted_card_width()`: the forest demo's widths left each card 25-40% narrower than its mesh, which showed as every tree thinning across the 38-52 m hand-over.
- Art: the runner, music and sounds are the content pack `openglcontext-hill-runner/assets` (`content.py`, `release-assets.py`, shipped `packs.json`), fetched from a GitHub release on the first run with a question first, and read from the checkout's `assets/` where there is one; the wheel carries none. Published by `tools/publish-content.py`.
- Tiles are made in two worker processes (`tiles.TileMaker`, which returns `TileData` arrays; `HillTiles.assemble` builds the nodes in the game), since threads of the game's process got a few per cent of the interpreter lock from the render thread: a tile took 4-13 s in the game and 0.3 s alone.
- Tiles are built around the start of their chunk and drawn translated to it, so vertex coordinates stay
  small and precise at any distance; textures are laid from the same origin.
- Rules without GL: course, runner, game, pilot, cues, chase, session. A pilot runs generated courses to
  3500 m in every policy for the forks (always, never, by turns) and survives them all.
- The runner is an engine character in the physics world (`runner`, `world`): the rules own the distance, the speed and the path, and the character, given each step a move toward where the rules have it with the speed that reaches it (`set_move(..., speed=)`), stands on the ground, jumps under gravity of 42 m/s squared (a jump of 1.5 m at any speed and on any slope, `jumpFollowsSlope`), slides, is knocked down and gets up. The physics frame steps and animates the character with the world (the context runs it after `OnIdle`; `Session.step` and `Game.advance` run it with no window), and the rules run in the character's own `before-step` and `after-step` handlers at 1/120 s, which the engine added for this. The clip, the turn of the body, the lean and the foot falls are the engine's (`Locomotion`, `Facing`, `footstep`); the camera is `FollowCamera` with one rule for the caves (`chase`), which reads the ceiling once for both of its reaches, and none where no cave is near, and the floor under it in one call of the ground (`World.heights`).
- A hit is the rules' verdict, from bands and lanes. The shapes in the world agree with it: of 12 first hits of runs with no one playing, the runner's capsule was within 0.11 m of the obstacle's body at each; of 44 passes by the pilot, it was within that of the body in 2, both toes over a log that the rules forgive. A shape contact would turn those two into hits, so the rules decide and the shapes report (`tests/test_hits.py`).
- Slide clip: `grass-clumps/slide.py` adds `Slide` to the UAL figure; `assets/runner.glb` is its output.
- Scale: trails 0.5 m wide and 0.2 m apart; the camera sits above head height with the feet at the bottom
  of the frame.
- Barriers a metre high across one or two paths, as logs, boulders, gates and walls, with coins kept out of
  their way. Coins are textured; jewels are cut in facets and hang where a jump reaches.
- Countries (forest, rocks, sand, meadow, dense forest) along the hill and a wandering trail. The land is
  cut down to every trail and rises beside it. Where two countries meet the second ground is blended over
  the first.
- Forks: two extra paths on a side draw away through another country and rejoin. The pilot takes or
  declines them.
- Ground: metre- and hand-sized relief, patches of lush and dry ground by vertex colour, rocks, CC0
  photographs for the ground and the trails.
- Forest: the forest demo's trees through `VegetationField`, planted a stretch at a time on a worker, and its
  grass, ferns and flowers through `GroundCover`. Trees keep clear of every path by their crown radius.
- Window: tiles, runner, coins and jewels, HUD, pause, credits and end-of-run screens, music and effects,
  shadows. Where the runner stands, how it is turned and where the camera is come from `Session`.
- Credits printed at start and shown from the menu.
- Hits: a hit knocks the runner down for 1.3 s (the Roll clip) and resets the speed, and costs a continue of 100 coins counted down over that time (`Game.owed`, `CONTINUE_COST`); too few coins end the run at the hit with the coins kept. A jewel is worth its 5 in coins. The edge shading is the
  engine's `DamageIndicator` (`level`, `hurt_all`), whole while the coins count and clear when they are paid, and the coin readout flashes red. Main screen with Play and Demo.
- Caves: `Course.caves` (a cave takes the place of a fork), `ceiling`, `jump_clear`, `Kind.CREVICE`; the valley over a cave is filled
  to the hills beside it and the tunnel is bored through the fill (`tunnel`, `portal`), rock country is forced in and out of a cave, crevices are cut into the floor
  (`Landscape.footing` is where feet stand); the tunnel's rock, the ground about its openings and the torches are tile meshes with a point light
  at each flame; `atmosphere` darkens the sun, the environment light and the fog; the chase camera ducks.
  The engine binds the nearest lights when a scene has more than the shader's slots.
- Music: Medieval: Market Day (CC0), a faster folk loop than Virtual Rush.
- Engine services: sounds play through `context.audio`; the hill is in `context.physics` (`bodies`): the footing of each chunk as a height field on a half-metre lattice (`ChunkGround`, 17 microseconds a query), a box for each barrier, a trigger for each crevice, coin and jewel, and the walls of a cave from the tile data (`TileData.walls`). A chunk has its bodies from 150 m ahead of the runner to 40 m behind it. A hit throws 12 coins (`spill`) as dynamic bodies, at most 48 at a time, each removed after 4 s. A log stays in the mesh of its tile and does not tumble.
- Jumps and slides on the engine character (2026-11-01). On the Jolt character the runner left the
  picture: the camera's sweep met the log or bough the runner was about to pass, between the runner and
  the look point 3 m ahead, and pulled the camera in 2 m from the look point, in front of the runner
  (seed 1's bough at 170 m: the runner 1.1 m behind the camera, 113 of 135 frames out of the picture at
  30 fps). The camera snapped at a run's start glided up from rest and stood in front of a runner at
  24 m/s for 9 frames. The camera followed the rules' place, which moves in whole 1/120 s steps, while
  the figure is drawn between steps. The jump's lift went through the camera's glide and lagged it. A
  slide begun at landing read the capsule 0.55 m high for a frame (`JoltController.read`). A ballistic
  jump rose 2.04 m over a brow and 1.35 m on the steepest slope. Fixed: the runner is the camera's
  subject (`FollowCamera.target(subject=)`, the sweep starts where the arm passes it), logs and boughs
  are out of the sweep (`HillBodies.barriers`, which since 2026-11-02 holds the walls too), `snap` starts the glide settled, the camera follows
  `Runner.drawn`, the lift is added after the glide, `CAMERA_BACK` is 6.2 m so the figure and a slide
  stay in the picture, and the runner keeps a jump on the rules' arc over the ground (`Runner._fly`).
  `tests/test_playthrough.py` holds the figure in the picture, in front of the camera and moving
  smoothly, at 30, 60 and 144 fps and through a 20 ms hitch; the suite before it stepped the camera
  with the runner's own step at the frame's length, set the rules' distance directly and never
  projected the runner through the camera.
- Camera in tunnels (2026-11-02). In a tunnel the camera stands 1.1 m right of the path and looks 1.2 m
  left of it, and a boulder wall in the path beside the runner overlapped the sweep's sphere where
  the arm passes the runner: the sweep answered 0, the arm came in to half its length in one frame,
  and the camera stood square behind the runner, then eased back out at 4 per second (seed 1, 45 m
  into the cave: 1.15 m of sideways travel in a frame). Fixed: every barrier is out of the sweep, and
  the camera's sweep meets the tunnel alone. `test_the_arm_holds_its_length_through_a_tunnel_with_walls_across_the_paths`.

## Open

- Rivers to swim: a swim state with `Swim_Fwd_Loop`, and a country with water.
- A branch always rejoins the trail. A branch that becomes the trail, and a trail that ends, need a course
  that depends on the runner's choices.
- The fork and country schedules are fixed arrays: 3000 forks (about 3000 km) and 6000 countries. Past
  them the hill carries on with the last country and no more forks. A schedule made block by block would
  have no end.
- The game-over screen is latched by the window (`_game_over_shown`); the rest of the window's logic is in
  `Session`.
- The engine's splat ground (`SplatTerrain`, `GroundShading`) reads one control map over a bounded world;
  an endless hill needs a control map that repeats.
- Sign posts at a fork's start; each country's fog and sky colour.
- The slide reads small from behind the runner; a lower camera during a slide would show the pose.

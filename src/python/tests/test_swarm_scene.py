#-----------------------------------------------------------------------------------------------------------------------
# Module:  test_swarm_scene.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Independent acceptance suite for gaussian_isosurfaces.scenes.swarm (Scene B, the 8-particle swarm scene).
#
#   This suite exercises the PUBLIC behaviour of SwarmScene but DERIVES every expected value from the swarm's own
#   requirements, NOT from the internals of swarm.py:
#
#   - The five abstract per-frame hooks.
#   - The cross-frame angle-vector advance.
#   - The single non-scheduled style.
#   - The constant-step grid reuse.
#   - The optional pi-labelled HUD format.
#
#   If a check below disagrees with the implementation, the TEST is the oracle: the load-bearing advance increment
#   (pi/8192 on ALL THREE components) and the centres re-derivation are reported faithfully and are NEVER weakened to
#   make a buggy implementation pass (adversarial integrity).
#
#   Where the expectations come from (explained inline against each test):
#
#   - CENTRES vs INDEPENDENT ADVANCE: motion.swarm_centers is the trusted orbit primitive (it already implements the
#     per-particle ParameterRotate call INCLUDING the angle-vs-amplitude phase split). The scene MUST NOT re-apply or
#     double-count any of that - it just passes the current shared angle vector T straight in. This suite re-derives
#     ONLY the cross-frame advance: T starts [0, 0, 0]; each frame the reference centres are swarm_centers ( T ); THEN
#     T += pi/8192. The scene's per-frame centres must equal that reference, frame for frame. The advance happens AFTER
#     the field is built, so frame N uses the pre-increment T.
#
#   - 8 DISTINCT ORBITS: centers ( frame ) is an (8, 3) array with 8 distinct rows (at frame 1 every x is 0 but the
#     (y, z) pairs are all distinct), and a later frame's centres differ from frame 1 (the swarm moved).
#
#   - T ADVANCE = pi/8192 on ALL THREE components: one advance_time raises every component of the angle vector by
#     exactly pi/8192; k advances give k*pi/8192; and the scene after k advances reproduces
#     swarm_centers ( full(3, k*pi/8192) ). The increment is recomputed here independently as math.pi / 8192 (NOT
#     imported as the only source of truth).
#
#   - STYLE FLAG WIRING: style ( frame ) == swarm_style ( config.wireframe, config.oblique ) for all four (wireframe,
#     oblique) combinations. swarm_style is the trusted style primitive; the test confirms the SCENE forwards the two
#     config flags to it (default solid blue Phong / view (0,0) / orthographic; --wireframe -> white wireframe +
#     lighting off; --oblique -> view (45, 22.5)). The expected fields are also pinned independently of swarm_style.
#
#   - variance / resolution_step / default_config: variance ( frame ) is the constant 1.0; resolution_step ( frame ) is
#     the constant 0.25 (and follows the --resolution override); default_config () carries the swarm defaults.
#
#   - CONSTANT-STEP GRID REUSE (via the real BaseScene loop): a short run reuses ONE grid object across all frames
#     (BaseScene caches a constant step). Captured by recording the live field's grid OBJECT each frame and comparing
#     identity (objects kept alive, not raw id).
#
#   - HUD LABEL: SwarmScene.hud_label pins the verbatim MATLAB x-label format
#     strcat ( '\pi =', ' ', num2str ( T(1), 3 ) ) - a space INSIDE "\pi =" but NONE before the number (MATLAB strcat
#     trims the lone ' '), the raw (NOT divided-by-pi) T(1) value, and 3-significant-digit formatting. The on-screen
#     overlay is omitted here; only the format helper is pinned.
#
#   - REGISTRY: SCENES carries BOTH 'cinematic' and 'swarm'; the swarm entry is SwarmScene, a BaseScene subclass.
#
#   Testing strategy:
#
#   - The scene-logic (hooks + advance) is GL-free, so a recording STUB renderer (StubRenderer, no OpenGL) drives the
#     loop tests. Hook tests call the hooks directly. A FRESH scene is built for each independent-advance reference
#     because the scene carries per-frame angle-vector state.
#   - ONE end-to-end test uses the REAL IsosurfaceRenderer offscreen + an MP4 in tmp_path; it is the only GL-dependent
#     test and is gated on a session-scoped gl_available probe. Every other test runs UNCONDITIONALLY (no GL). All movie
#     outputs go to pytest's tmp_path. Frame counts are kept SMALL because the swarm grid is 49^3 - the dominant
#     per-frame cost.
#-----------------------------------------------------------------------------------------------------------------------

import math
import os

import numpy as np

import pytest

import pyvista as pv

from gaussian_isosurfaces.config       import AppConfig
from gaussian_isosurfaces.motion       import swarm_centers, SWARM_PHASE_INCREMENT, SWARM_PARTICLE_COUNT
from gaussian_isosurfaces.style        import swarm_style
from gaussian_isosurfaces.renderer     import IsosurfaceRenderer
from gaussian_isosurfaces.scenes       import SCENES, BaseScene
from gaussian_isosurfaces.scenes.base  import BaseScene as BaseSceneDirect
from gaussian_isosurfaces.scenes.swarm import SwarmScene


#-----------------------------------------------------------------------------------------------------------------------
# Independently-derived swarm constants (recomputed, NOT taken as the sole source).
#
# Description:
#
#   The per-frame angle-vector advance is pi/8192 on EVERY component (Ti/8 with Ti = pi/1024); the particle count is 8.
#   Both are recomputed here from first principles so the advance / count expectations below are an independent oracle,
#   even though the motion module also exposes them.
#-----------------------------------------------------------------------------------------------------------------------

EXPECTED_PHASE_INCREMENT = math.pi / 8192.0              # Ti/8 = pi/8192 - per-frame advance of every T component.
EXPECTED_PARTICLE_COUNT  = 8                             # N - swarm particle (centre) count.

# Style oracle literals (the swarm's single non-scheduled style).

SWARM_FACE_BLUE      = ( 0.0, 0.0, 1.0 )                 # Default solid blue face.
WIREFRAME_EDGE_WHITE = ( 1.0, 1.0, 1.0 )                 # White edge in wireframe mode.
VIEW_FRONT           = ( 0.0, 0.0 )                      # Default front-on view.
VIEW_OBLIQUE         = ( 45.0, 22.5 )                    # --oblique view.
PROJECTION_ORTHO     = "orthographic"                    # Swarm is always orthographic.


#-----------------------------------------------------------------------------------------------------------------------
# Class: StubRenderer
#
# Description:
#
#   A GL-free recording double of the renderer interface the loop drives - a stand-in for renderer.IsosurfaceRenderer.
#   It implements exactly the renderer methods BaseScene.run () calls and records what the loop did so the behaviour is
#   assertable WITHOUT OpenGL:
#
#   - Per-frame methods: set_mesh, set_camera, set_axes, render, write_frame.
#   - Lifecycle methods: start, open_movie, show_interactive, close.
#   - Stop hooks: the requested_stop property and on_key.
#   - Recorded: the per-frame styles and views seen (to confirm the loop applied the swarm's single style), plus the
#     lifecycle tallies.
#
#   requested_stop never rises (there is no key/window input offscreen), so the frame budget is the authoritative stop.
#
# Attributes:
#
#   styles_seen   : The per-frame style objects handed to set_mesh, in order.
#   views_seen    : The per-frame camera views handed to set_camera, in order.
#   start_count   : Lifecycle tally - number of start calls.
#   close_count   : Lifecycle tally - number of close calls.
#   render_count  : Per-frame tally - number of render calls.
#-----------------------------------------------------------------------------------------------------------------------

class StubRenderer:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: __init__
    #
    # Description:
    #
    #   Create the stub with empty recordings and a never-raised stop flag.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def __init__ ( self ):

        # Create the stub with empty recordings and a never-raised stop flag.

        self.styles_seen  = []
        self.views_seen   = []
        self.start_count  = 0
        self.close_count  = 0
        self.render_count = 0

        # Internal stop flag (polled by the loop via the requested_stop property; never rises here).

        self._requested_stop = False

    #------------------------------------------------------------------------------------------------
    # Lifecycle.
    #------------------------------------------------------------------------------------------------

    #-------------------------------------------------------------------------------------------------------------------
    # Function: start
    #
    # Description:
    #
    #   Record the start call and return self (matching the real renderer's start contract).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   self - the stub renderer (the real renderer returns self).
    #-------------------------------------------------------------------------------------------------------------------

    def start ( self ):

        # Record the start call and return self (matching the real renderer's start contract).

        self.start_count += 1

        # Return to caller (the real renderer returns self).

        return self

    #-------------------------------------------------------------------------------------------------------------------
    # Function: open_movie
    #
    # Description:
    #
    #   Accept a movie path (no recording is exercised by the loop test; present for completeness).
    #
    # Arguments:
    #
    #   path : The movie output path the loop would stream frames to.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def open_movie ( self, path ):

        # Accept a movie path (no recording is exercised by the loop test; present for completeness).

        pass

    #-------------------------------------------------------------------------------------------------------------------
    # Function: show_interactive
    #
    # Description:
    #
    #   Accept the live-window open (interactive runs only; present for completeness).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def show_interactive ( self ):

        # Accept the live-window open (interactive runs only; present for completeness).

        pass

    #-------------------------------------------------------------------------------------------------------------------
    # Function: close
    #
    # Description:
    #
    #   Record the close call (the loop must always reach this via try / finally).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def close ( self ):

        # Record the close call (the loop must always reach this via try / finally).

        self.close_count += 1

    #------------------------------------------------------------------------------------------------
    # Per-frame pipeline.
    #------------------------------------------------------------------------------------------------

    #-------------------------------------------------------------------------------------------------------------------
    # Function: set_mesh
    #
    # Description:
    #
    #   Record one mesh placement; the style drives the per-frame style assertions.
    #
    # Arguments:
    #
    #   mesh  : The contour mesh for the frame (unused by the stub).
    #   style : The frame's resolved StyleState (recorded for the per-frame style assertions).
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def set_mesh ( self, mesh, style ):

        # Record one mesh placement; the style drives the per-frame style assertions.

        self.styles_seen.append ( style )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: set_camera
    #
    # Description:
    #
    #   Record one camera update; the view is the style's view tuple.
    #
    # Arguments:
    #
    #   view : The (azimuth, elevation) camera view for the frame.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def set_camera ( self, view ):

        # Record one camera update; the view is the style's view tuple.

        self.views_seen.append ( view )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: set_axes
    #
    # Description:
    #
    #   Accept one axes update for the frame's style (no assertion needs the raw call).
    #
    # Arguments:
    #
    #   style : The frame's resolved StyleState (unused by the stub).
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def set_axes ( self, style ):

        # Accept one axes update for the frame's style (no assertion needs the raw call).

        pass

    #-------------------------------------------------------------------------------------------------------------------
    # Function: render
    #
    # Description:
    #
    #   Record one render (the natural per-frame marker).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def render ( self ):

        # Record one render (the natural per-frame marker).

        self.render_count += 1

    #-------------------------------------------------------------------------------------------------------------------
    # Function: write_frame
    #
    # Description:
    #
    #   Accept one streamed frame (only called when config.movie_path is set).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def write_frame ( self ):

        # Accept one streamed frame (only called when config.movie_path is set).

        pass

    #------------------------------------------------------------------------------------------------
    # Stop flag (ESC / window-close); never rises in these tests (no key/window input offscreen).
    #------------------------------------------------------------------------------------------------

    #-------------------------------------------------------------------------------------------------------------------
    # Function: requested_stop
    #
    # Description:
    #
    #   The ESC / window-close stop flag the loop polls each iteration (never True here).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   The internal stop flag (always False in these tests).
    #-------------------------------------------------------------------------------------------------------------------

    @property
    def requested_stop ( self ):

        # The ESC / window-close stop flag the loop polls each iteration (never True here).

        # Return to caller.

        return self._requested_stop

    #-------------------------------------------------------------------------------------------------------------------
    # Function: on_key
    #
    # Description:
    #
    #   Set the stop flag, mirroring the real renderer's ESC callback (unused in these tests).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def on_key ( self ):

        # Set the stop flag, mirroring the real renderer's ESC callback (unused in these tests).

        self._requested_stop = True


#-----------------------------------------------------------------------------------------------------------------------
# Class: GridRecordingStubRenderer
#
# Description:
#
#   A StubRenderer that also snapshots the scene's live grid each frame, recording scene._current_field.grid on each
#   set_mesh call. The constant-step grid-reuse test needs the live field's grid OBJECT at each frame. By the time the
#   loop calls set_mesh the frame's field has been resolved, so set_mesh reads scene._current_field.grid and stores the
#   OBJECT (kept alive so identity comparison is reliable - a raw id() is reused by CPython once a rebuilt grid is
#   freed). The scene is injected after construction via bind_scene (the scene needs the renderer to be built first).
#
# Attributes:
#
#   recorded_grids : The live grid OBJECT seen each frame, in order (kept alive for identity).
#   _scene         : The bound scene whose _current_field is read each frame (None until bound).
#-----------------------------------------------------------------------------------------------------------------------

class GridRecordingStubRenderer ( StubRenderer ):

    #-------------------------------------------------------------------------------------------------------------------
    # Function: __init__
    #
    # Description:
    #
    #   Create the stub with an empty grid recording and no bound scene yet.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def __init__ ( self ):

        # Create the stub with an empty grid recording and no bound scene yet.

        super ().__init__ ()

        self.recorded_grids = []
        self._scene         = None

    #-------------------------------------------------------------------------------------------------------------------
    # Function: bind_scene
    #
    # Description:
    #
    #   Bind the scene whose live grid should be snapshotted each frame.
    #
    # Arguments:
    #
    #   scene : The SwarmScene driving this renderer (its _current_field is read).
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def bind_scene ( self, scene ):

        # Bind the scene whose live grid should be snapshotted each frame.

        self._scene = scene

    #-------------------------------------------------------------------------------------------------------------------
    # Function: set_mesh
    #
    # Description:
    #
    #   Snapshot the scene's live grid object, then record the style as the base stub does.
    #
    # Arguments:
    #
    #   mesh  : The contour mesh for the frame (passed through to the base stub).
    #   style : The frame's resolved StyleState (passed through to the base stub).
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def set_mesh ( self, mesh, style ):

        # Snapshot the scene's live grid object, then record the style as the base stub does.

        # By now the loop has resolved the frame's field, so this is the grid the volume was summed on.

        if self._scene is not None:

            self.recorded_grids.append ( self._scene._current_field.grid )

        super ().set_mesh ( mesh, style )


#-----------------------------------------------------------------------------------------------------------------------
# Independent reference for the cross-frame angle-vector advance.
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: _reference_centers
#
# Description:
#
#   Reproduce the swarm per-frame centres for the first n_frames frames INDEPENDENTLY. Threads the angle vector T
#   exactly as BaseScene drives the scene: T starts [0, 0, 0]; per frame the centres are swarm_centers ( T ) (the
#   trusted orbit primitive that already applies the per-particle phase split - it is passed the CURRENT T straight,
#   with no extra offset), and THEN T advances by pi/8192 on every component (the advance happens after the field is
#   built, so frame N uses the pre-increment T). Only the cross-frame advance is re-implemented here; the orbit math is
#   the trusted primitive.
#
# Arguments:
#
#   n_frames : Number of frames to generate (1-based, frames 1 .. n_frames).
#
# Returns:
#
#   A list of (8, 3) ndarrays, one per frame, in frame order.
#-----------------------------------------------------------------------------------------------------------------------

def _reference_centers ( n_frames ):

    # Reproduce the swarm per-frame centres for the first n_frames frames independently.

    t_vec   = np.zeros ( 3 )
    centers = []

    for _ in range ( n_frames ):

        # Evaluate this frame from the CURRENT angle vector (no offset added by the scene) ...

        centers.append ( swarm_centers ( t_vec ) )

        # ... then advance EVERY component by pi/8192 AFTER the field is built.

        t_vec = t_vec + EXPECTED_PHASE_INCREMENT

    # Return the per-frame centres to the caller.

    return centers


#-----------------------------------------------------------------------------------------------------------------------
# Function: _drive_scene_centers
#
# Description:
#
#   Drive a scene's centers / advance_time hooks the way BaseScene does, for n_frames. BaseScene calls centers ( frame )
#   exactly once per frame, BEFORE advance_time; the swarm scene carries angle-vector state, so the call order is
#   load-bearing and is reproduced here exactly (centers then advance_time, once per 1-based frame). No renderer is
#   touched.
#
# Arguments:
#
#   scene    : A freshly-constructed SwarmScene (its angle-vector state must be pristine).
#   n_frames : Number of frames to drive (1-based, frames 1 .. n_frames).
#
# Returns:
#
#   A list of the per-frame centre arrays the scene produced, in frame order.
#-----------------------------------------------------------------------------------------------------------------------

def _drive_scene_centers ( scene, n_frames ):

    # Drive a scene's centers / advance_time hooks the way BaseScene does, for n_frames.

    produced = []

    for frame in range ( 1, n_frames + 1 ):

        produced.append ( np.asarray ( scene.centers ( frame ), dtype = float ) )
        scene.advance_time ()

    # Return the scene's per-frame centres to the caller.

    return produced


#-----------------------------------------------------------------------------------------------------------------------
# Independent oracle for the swarm style (NOT copied from style.py / swarm.py).
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: _expected_style_attributes
#
# Description:
#
#   Independently compute the swarm style attributes for the two flags. The swarm has ONE non-scheduled style: solid
#   blue Phong by default, white wireframe + lighting off when wireframe is True; the view is front (0, 0) by default or
#   oblique (45, 22.5) when oblique is True; the projection is ALWAYS orthographic, with grid + axis on. Reproduced from
#   the swarm style rules directly (NOT by calling swarm_style).
#
# Arguments:
#
#   wireframe : True for white wireframe + lighting off; False for solid blue Phong.
#   oblique   : True for the oblique view (45, 22.5); False for the front view (0, 0).
#
# Returns:
#
#   A dict of the load-bearing StyleState attributes (wireframe / face_color / edge_color / lighting / view / grid /
#   axis / projection).
#-----------------------------------------------------------------------------------------------------------------------

def _expected_style_attributes ( wireframe, oblique ):

    # Independently compute the swarm style attributes for the two flags.

    view = VIEW_OBLIQUE if oblique else VIEW_FRONT

    if wireframe:

        # White wireframe, no face, lighting off (always orthographic, grid + axis on).

        return {
            "wireframe": True,
            "face_color": None,
            "edge_color": WIREFRAME_EDGE_WHITE,
            "lighting": False,
            "view": view,
            "grid": True,
            "axis": True,
            "projection": PROJECTION_ORTHO,
        }

    # Default: solid blue Phong, no edge, lighting on (always orthographic, grid + axis on).

    return {
        "wireframe": False,
        "face_color": SWARM_FACE_BLUE,
        "edge_color": None,
        "lighting": True,
        "view": view,
        "grid": True,
        "axis": True,
        "projection": PROJECTION_ORTHO,
    }


#-----------------------------------------------------------------------------------------------------------------------
# Config / scene helpers.
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: _swarm_config
#
# Description:
#
#   Build an offscreen swarm config with a chosen frame budget (and optional overrides).
#
# Arguments:
#
#   frames    : The frame budget (config.frames).
#   overrides : Extra with_overrides keys (e.g. wireframe, oblique, movie_path, half_extent).
#
# Returns:
#
#   A frozen config.AppConfig for the swarm scene with the given overrides.
#-----------------------------------------------------------------------------------------------------------------------

def _swarm_config ( frames, **overrides ):

    # Build an offscreen swarm config with a chosen frame budget (and optional overrides).

    return AppConfig.for_scene ( "swarm" ).with_overrides (
        offscreen = True,
        frames    = frames,
        **overrides,
    )


#-----------------------------------------------------------------------------------------------------------------------
# Function: _fresh_scene
#
# Description:
#
#   Construct a fresh SwarmScene over a stub renderer and an offscreen swarm config. A FRESH scene is essential for any
#   independent-advance reference because the scene mutates its angle vector each frame; a reused scene would start
#   mid-advance.
#
# Arguments:
#
#   frames    : The frame budget for the config.
#   overrides : Extra config overrides.
#
# Returns:
#
#   A new SwarmScene whose angle-vector state is pristine.
#-----------------------------------------------------------------------------------------------------------------------

def _fresh_scene ( frames = 4, **overrides ):

    # Construct a fresh SwarmScene over a stub renderer and an offscreen swarm config.

    return SwarmScene ( StubRenderer (), _swarm_config ( frames, **overrides ) )


#-----------------------------------------------------------------------------------------------------------------------
# GL probe (only the single end-to-end MP4 test depends on this; every other test is GL-free).
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: _probe_offscreen_rendering
#
# Description:
#
#   Try to create a tiny offscreen Plotter and screenshot a sphere.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   ( ok, reason ): ok is True when offscreen rendering produced a non-None image; otherwise ok is False and reason
#   explains why (used as the skip message).
#-----------------------------------------------------------------------------------------------------------------------

def _probe_offscreen_rendering ():

    # Try to create a tiny offscreen Plotter and screenshot a sphere.

    plotter = None

    try:

        plotter = pv.Plotter ( off_screen = True, window_size = ( 64, 64 ) )
        plotter.add_mesh ( pv.Sphere () )
        plotter.show ( auto_close = False )

        image = plotter.screenshot ( return_img = True )

        if image is None:

            return False, "offscreen screenshot returned None (no usable GL context)."

        return True, ""

    except Exception as error:                                          # noqa: BLE001 - any GL failure -> skip.

        return False, f"offscreen rendering unavailable: {error!r}"

    finally:

        if plotter is not None:

            try:

                plotter.close ()

            except Exception:                                           # noqa: BLE001 - best-effort cleanup.

                pass


#-----------------------------------------------------------------------------------------------------------------------
# Function: gl_available
#
# Description:
#
#   Session-scoped GL probe; skips the (single) render-dependent test when offscreen GL is unavailable.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   True when offscreen rendering works. When it does not, the test is skipped with the probe's reason, so every GL-free
#   test still runs on a headless box.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.fixture ( scope = "session" )
def gl_available ():

    # Session-scoped GL probe; skips the (single) render-dependent test when offscreen GL is unavailable.

    ok, reason = _probe_offscreen_rendering ()

    if not ok:

        pytest.skip ( reason )

    return True

#====================================================================================================
# Test group 8 - REGISTRY: 'swarm' maps to SwarmScene; both scenes present.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_registry_has_both_cinematic_and_swarm
#
# Description:
#
#   SCENES carries BOTH 'cinematic' and 'swarm', and 'swarm' is SwarmScene. The registry holds at least those two keys,
#   and the swarm entry resolves to a BaseScene subclass. The re-exported BaseScene must be the very class defined in
#   scenes.base.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_registry_has_both_cinematic_and_swarm ():

    # SCENES carries both 'cinematic' and 'swarm', and 'swarm' is SwarmScene.

    assert isinstance ( SCENES, dict )
    assert "cinematic" in SCENES
    assert "swarm" in SCENES
    assert SCENES [ "swarm" ] is SwarmScene
    assert issubclass ( SwarmScene, BaseScene )
    assert issubclass ( SCENES [ "swarm" ], BaseSceneDirect )
    assert BaseScene is BaseSceneDirect

#====================================================================================================
# Test group 5 - default_config + variance + resolution_step.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_default_config_carries_the_swarm_defaults
#
# Description:
#
#   SwarmScene.default_config() returns the authoritative swarm defaults. Scene 'swarm', half-extent 6.0, variance 1.0,
#   fps 60, frames 600, constant resolution_step 0.25 (NOT None - the swarm has no schedule), isovalue 0.5, vtk contour
#   backend, green grid [0, 0.5, 0], orthographic projection, black background, wireframe / oblique both off by default.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_default_config_carries_the_swarm_defaults ():

    # SwarmScene.default_config() returns the authoritative swarm defaults.

    config = SwarmScene.default_config ()

    assert isinstance ( config, AppConfig )
    assert config.scene == "swarm"
    assert config.half_extent == 6.0
    assert config.variance == 1.0
    assert config.fps == 60
    assert config.frames == 600
    assert config.resolution_step == 0.25                            # constant step (NOT None / schedule)
    assert config.isovalue == 0.5
    assert config.contour_backend == "vtk"
    assert config.grid_color == ( 0.0, 0.5, 0.0 )
    assert config.projection == "orthographic"
    assert config.background_color == "black"
    assert config.wireframe is False
    assert config.oblique is False


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_variance_is_constant_one
#
# Description:
#
#   variance(frame) is the constant 1.0 for every frame (v = 1.0). The swarm variance is fixed (no schedule), so a
#   representative spread of frames must each return exactly config.variance == 1.0.
#
# Arguments:
#
#   frame : The 1-based frame counter (parametrized across a representative spread).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( "frame", [ 1, 2, 7, 100, 600 ] )
def test_variance_is_constant_one ( frame ):

    # variance(frame) is the constant 1.0 for every frame.

    scene = _fresh_scene ( frames = 4 )

    assert scene.variance ( frame ) == 1.0
    assert scene.variance ( frame ) == scene.config.variance


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_resolution_step_is_constant_quarter
#
# Description:
#
#   resolution_step(frame) is the constant 0.25 for every frame (a constant step, no schedule). The swarm has no
#   resolution schedule, so the step is the single config.resolution_step (0.25) for every frame - this is what makes
#   BaseScene build the 49^3 grid once and reuse it.
#
# Arguments:
#
#   frame : The 1-based frame counter (parametrized across a representative spread).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( "frame", [ 1, 2, 5, 50, 600 ] )
def test_resolution_step_is_constant_quarter ( frame ):

    # resolution_step(frame) is the constant 0.25 for every frame (a constant step, no schedule).

    scene = _fresh_scene ( frames = 4 )

    assert scene.resolution_step ( frame ) == 0.25
    assert scene.resolution_step ( frame ) == scene.config.resolution_step


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_resolution_override_beats_constant_step
#
# Description:
#
#   A constant resolution_step override (--resolution) wins for every frame. With with_overrides(resolution_step=0.5)
#   the default 0.25 is replaced by 0.5 in every frame - confirming the step is read straight from the config, not
#   hard-coded.
#
# Arguments:
#
#   frame : The 1-based frame counter (parametrized across a representative spread).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( "frame", [ 1, 10, 600 ] )
def test_resolution_override_beats_constant_step ( frame ):

    # A constant resolution_step override (--resolution) wins for every frame.

    scene = _fresh_scene ( frames = 4, resolution_step = 0.5 )

    assert scene.resolution_step ( frame ) == 0.5

#====================================================================================================
# Test group 1 - CENTRES vs INDEPENDENT ADVANCE (the crux).
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_centers_match_independent_advanced_reference
#
# Description:
#
#   The scene's per-frame centres equal an INDEPENDENT advanced reference. Driving the scene the way BaseScene does
#   (centers(frame) then advance_time(), once per frame) must reproduce, frame for frame, a reference that threads
#   swarm_centers by hand: T starts [0, 0, 0]; each frame's centres are swarm_centers ( T ); THEN T advances by pi/8192
#   on every component. swarm_centers is the trusted orbit primitive (it already applies the per-particle phase
#   split); only the advance is re-derived here. A scene that re-applied or double-counted the phase split, or advanced
#   by the wrong amount / on the wrong components, would diverge from this reference.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_centers_match_independent_advanced_reference ():

    # The scene's per-frame centres equal an independent advanced reference.

    n_frames = 8

    scene    = _fresh_scene ( frames = n_frames )
    produced = _drive_scene_centers ( scene, n_frames )
    expected = _reference_centers ( n_frames )

    assert len ( produced ) == n_frames

    for frame_index, ( got, want ) in enumerate ( zip ( produced, expected ), start = 1 ):

        assert got.shape == ( EXPECTED_PARTICLE_COUNT, 3 ), f"frame {frame_index}: centres shape"
        np.testing.assert_allclose (
            got,
            want,
            rtol    = 0.0,
            atol    = 1e-12,
            err_msg = f"frame {frame_index}: centres differ from the independent advanced reference",
        )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_frame_one_centers_are_swarm_centers_of_zero
#
# Description:
#
#   Frame 1's centres are exactly swarm_centers ( [0, 0, 0] ) (the pre-increment T). The angle vector starts all-zero
#   and the advance happens AFTER the field is built, so frame 1 is evaluated at T == [0, 0, 0] - the scene must NOT
#   pre-advance or add any offset of its own (the only offset, n*pi/256, lives INSIDE swarm_centers). This pins the
#   boundary frame exactly.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_frame_one_centers_are_swarm_centers_of_zero ():

    # Frame 1's centres are exactly swarm_centers ( [0, 0, 0] ) (the pre-increment T).

    scene  = _fresh_scene ( frames = 2 )
    frame1 = np.asarray ( scene.centers ( 1 ), dtype = float )

    np.testing.assert_allclose ( frame1, swarm_centers ( np.zeros ( 3 ) ), rtol = 0.0, atol = 1e-12 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_centers_is_side_effect_free_within_a_frame
#
# Description:
#
#   centers(frame) has NO side effect on the angle vector (unlike the cinematic scene, where the field-building hook
#   mutates shared state, the swarm hook just reads the current T). Calling centers repeatedly WITHOUT advance_time must
#   return identical arrays every time - so the hook does not advance or mutate the shared angle vector. Only
#   advance_time advances it.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_centers_is_side_effect_free_within_a_frame ():

    # centers(frame) has no side effect on the angle vector (it just reads the current T).

    scene = _fresh_scene ( frames = 4 )

    first  = np.asarray ( scene.centers ( 1 ), dtype = float )
    second = np.asarray ( scene.centers ( 1 ), dtype = float )
    third  = np.asarray ( scene.centers ( 5 ), dtype = float )   # different frame arg, same (unadvanced) T

    np.testing.assert_array_equal ( first, second )
    np.testing.assert_array_equal ( first, third )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_centers_advance_is_per_scene_state_fresh_scene_resets
#
# Description:
#
#   The angle vector is PER-SCENE state: a fresh scene restarts the advance from [0, 0, 0]. A scene already driven
#   several frames has a non-zero angle vector; a brand-new scene must restart from the seed, so its frame-1 centres
#   equal swarm_centers ( [0, 0, 0] ) exactly. This guards against accidental module-level (shared) state in the
#   advance.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_centers_advance_is_per_scene_state_fresh_scene_resets ():

    # The angle vector is per-scene state: a fresh scene restarts the advance from [0, 0, 0].

    # Drive one scene a few frames (advancing its internal angle vector).

    warmed = _fresh_scene ( frames = 6 )
    _drive_scene_centers ( warmed, 6 )

    # A brand-new scene must restart from the all-zero seed.

    fresh        = _fresh_scene ( frames = 1 )
    fresh_frame1 = np.asarray ( fresh.centers ( 1 ), dtype = float )

    np.testing.assert_allclose ( fresh_frame1, swarm_centers ( np.zeros ( 3 ) ), rtol = 0.0, atol = 1e-12 )

#====================================================================================================
# Test group 2 - 8 DISTINCT ORBITS (swarm visual-parity checklist).
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_centers_shape_and_count
#
# Description:
#
#   centers(frame) is an (8, 3) array - exactly 8 particles. The swarm has N = 8 ParameterRotate particles, so every
#   frame's centres are an (8, 3) array (one [x, y, z] per particle). The count is recomputed independently as 8.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_centers_shape_and_count ():

    # centers(frame) is an (8, 3) array - exactly 8 particles.

    scene   = _fresh_scene ( frames = 2 )
    centers = np.asarray ( scene.centers ( 1 ), dtype = float )

    assert centers.shape == ( EXPECTED_PARTICLE_COUNT, 3 )
    assert EXPECTED_PARTICLE_COUNT == SWARM_PARTICLE_COUNT            # cross-check against the module constant


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_frame_one_has_eight_distinct_orbits
#
# Description:
#
#   Frame 1 has 8 DISTINCT particle centres ("8 distinct orbits"). At T == [0, 0, 0] every particle's x-component is 0
#   (the component-1 amplitude is 4*sin(n*0) = 0), but the (y, z) pairs differ per particle, so all 8 rows are distinct.
#   This pins that the swarm really is 8 separate orbits, not 8 coincident points.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_frame_one_has_eight_distinct_orbits ():

    # Frame 1 has 8 distinct particle centres ("8 distinct orbits").

    scene   = _fresh_scene ( frames = 2 )
    centers = np.asarray ( scene.centers ( 1 ), dtype = float )

    # All x are 0 at frame 1 (amplitude component 1 is 4*sin(n*0) = 0).

    np.testing.assert_array_equal ( centers [ :, 0 ], np.zeros ( EXPECTED_PARTICLE_COUNT ) )

    # The 8 (y, z) pairs are all distinct -> 8 distinct rows.

    yz_pairs = { ( float ( y ), float ( z ) ) for y, z in centers [ :, 1 : ] }

    assert len ( yz_pairs ) == EXPECTED_PARTICLE_COUNT
    assert len ( { tuple ( map ( float, row ) ) for row in centers } ) == EXPECTED_PARTICLE_COUNT


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_swarm_moves_later_frame_differs_from_frame_one
#
# Description:
#
#   A later frame's centres differ from frame 1's (the swarm is animated, it moves). After several advances the angle
#   vector is non-zero, so the centres differ from the frame-1 configuration - confirming the advance actually drives
#   motion (not a frozen scene).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_swarm_moves_later_frame_differs_from_frame_one ():

    # A later frame's centres differ from frame 1's (the swarm is animated, it moves).

    n_frames = 5

    scene    = _fresh_scene ( frames = n_frames )
    produced = _drive_scene_centers ( scene, n_frames )

    # The last frame's centres are not identical to frame 1's.

    assert not np.allclose ( produced [ -1 ], produced [ 0 ] )

#====================================================================================================
# Test group 3 - T ADVANCE = pi/8192 ON ALL THREE COMPONENTS.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_single_advance_raises_all_three_components_by_pi_over_8192
#
# Description:
#
#   One advance_time() raises EVERY component of the angle vector by exactly pi/8192. The advance is the load-bearing
#   slow increment: ALL THREE components advance together by pi/8192 per frame. This reads the scene's internal _t_vec
#   only to assert the increment magnitude / uniformity - the value itself is recomputed independently here. This
#   assertion MUST NOT be weakened.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_single_advance_raises_all_three_components_by_pi_over_8192 ():

    # One advance_time() raises every component of the angle vector by exactly pi/8192.

    scene = _fresh_scene ( frames = 4 )

    before = np.array ( scene._t_vec, dtype = float, copy = True )
    scene.advance_time ()
    after = np.array ( scene._t_vec, dtype = float, copy = True )

    delta = after - before

    # Every component advanced by exactly pi/8192 (uniform across all three).

    np.testing.assert_allclose ( delta, np.full ( 3, EXPECTED_PHASE_INCREMENT ), rtol = 0.0, atol = 1e-15 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_k_advances_give_k_times_increment_on_all_components
#
# Description:
#
#   After k advance_time() calls the angle vector is k*pi/8192 on every component. The angle vector starts [0, 0, 0]; k
#   advances accumulate k*pi/8192 uniformly across all three components (the swarm's slow advance). Verified for several
#   k including 0 (no advance).
#
# Arguments:
#
#   k : Number of advance_time() calls to apply (parametrized; 0 = no advance).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( "k", [ 0, 1, 3, 10 ] )
def test_k_advances_give_k_times_increment_on_all_components ( k ):

    # After k advance_time() calls the angle vector is k*pi/8192 on every component.

    scene = _fresh_scene ( frames = 4 )

    for _ in range ( k ):

        scene.advance_time ()

    expected = np.full ( 3, k * EXPECTED_PHASE_INCREMENT )

    np.testing.assert_allclose ( np.asarray ( scene._t_vec, dtype = float ), expected, rtol = 0.0, atol = 1e-13 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_scene_after_k_advances_matches_swarm_centers_of_full_increment
#
# Description:
#
#   After k advances centers() equals swarm_centers ( full(3, k*pi/8192) ). This ties the advance magnitude to the
#   OBSERVABLE centres: advancing k times then asking for the centres must reproduce swarm_centers evaluated at the
#   uniform angle vector k*pi/8192 - so the scene threads exactly that advance into the trusted primitive, with no extra
#   offset or double-count.
#
# Arguments:
#
#   k : Number of advance_time() calls to apply before reading centres (parametrized).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( "k", [ 1, 4, 9 ] )
def test_scene_after_k_advances_matches_swarm_centers_of_full_increment ( k ):

    # After k advances centers() equals swarm_centers ( full(3, k*pi/8192) ).

    scene = _fresh_scene ( frames = 4 )

    for _ in range ( k ):

        scene.advance_time ()

    produced = np.asarray ( scene.centers ( k + 1 ), dtype = float )
    expected = swarm_centers ( np.full ( 3, k * EXPECTED_PHASE_INCREMENT ) )

    np.testing.assert_allclose ( produced, expected, rtol = 0.0, atol = 1e-12 )

#====================================================================================================
# Test group 4 - STYLE FLAG WIRING: all four (wireframe, oblique) combinations.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_style_forwards_config_flags_to_swarm_style
#
# Description:
#
#   style(frame) equals swarm_style ( config.wireframe, config.oblique ) for all four flag combinations. The swarm has
#   ONE non-scheduled style selected by the two config flags. The scene must forward BOTH flags to swarm_style (the
#   trusted primitive). Each resolved StyleState is compared field by field against BOTH the primitive AND an
#   INDEPENDENT oracle: default -> solid blue Phong / view (0,0) / orthographic; --wireframe -> white wireframe +
#   lighting off; --oblique -> view (45, 22.5). Projection is always orthographic.
#
# Arguments:
#
#   wireframe : True for white wireframe + lighting off; False for solid blue Phong (parametrized).
#   oblique   : True for the oblique view (45, 22.5); False for the front view (0, 0) (parametrized).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( "wireframe", [ False, True ] )
@pytest.mark.parametrize ( "oblique", [ False, True ] )
def test_style_forwards_config_flags_to_swarm_style ( wireframe, oblique ):

    # style(frame) equals swarm_style ( config.wireframe, config.oblique ) for all four flag combinations.

    scene = _fresh_scene ( frames = 2, wireframe = wireframe, oblique = oblique )

    style    = scene.style ( 1 )
    expected = swarm_style ( wireframe, oblique )
    oracle   = _expected_style_attributes ( wireframe, oblique )

    # The scene forwarded the flags to swarm_style (object equality of the frozen dataclass).

    assert style == expected, f"style({wireframe=}, {oblique=}) must equal swarm_style of the same flags"

    # ... and matches the independent oracle field by field.

    assert style.wireframe == oracle [ "wireframe" ]
    assert style.face_color == oracle [ "face_color" ]
    assert style.edge_color == oracle [ "edge_color" ]
    assert style.lighting == oracle [ "lighting" ]
    assert tuple ( style.view ) == oracle [ "view" ]
    assert style.grid == oracle [ "grid" ]
    assert style.axis == oracle [ "axis" ]
    assert style.projection == oracle [ "projection" ]


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_default_style_is_blue_phong_front_ortho
#
# Description:
#
#   The DEFAULT swarm style is solid blue Phong, front view (0, 0), orthographic. With both flags off (the for_scene
#   defaults) the style is the swarm default: solid blue face, lighting on, no wireframe, front-on view, orthographic
#   projection, grid + axis on.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_default_style_is_blue_phong_front_ortho ():

    # The default swarm style is solid blue Phong, front view (0, 0), orthographic.

    scene = _fresh_scene ( frames = 2 )
    style = scene.style ( 1 )

    assert style.wireframe is False
    assert style.face_color == SWARM_FACE_BLUE
    assert style.lighting is True
    assert tuple ( style.view ) == VIEW_FRONT
    assert style.projection == PROJECTION_ORTHO
    assert style.grid is True
    assert style.axis is True


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_wireframe_flag_gives_white_wireframe_lighting_off
#
# Description:
#
#   --wireframe gives a white wireframe with lighting OFF. The wireframe style has no face colour, a white edge, and
#   lighting off; the view / projection are unaffected by the wireframe flag (still front / orthographic by default).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_wireframe_flag_gives_white_wireframe_lighting_off ():

    # --wireframe gives a white wireframe with lighting off.

    scene = _fresh_scene ( frames = 2, wireframe = True )
    style = scene.style ( 1 )

    assert style.wireframe is True
    assert style.face_color is None
    assert style.edge_color == WIREFRAME_EDGE_WHITE
    assert style.lighting is False
    assert style.projection == PROJECTION_ORTHO


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_oblique_flag_gives_oblique_view
#
# Description:
#
#   --oblique switches the view to (45, 22.5); orthographic and (default) blue Phong are unchanged.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_oblique_flag_gives_oblique_view ():

    # --oblique switches the view to (45, 22.5); orthographic and (default) blue Phong are unchanged.

    scene = _fresh_scene ( frames = 2, oblique = True )
    style = scene.style ( 1 )

    assert tuple ( style.view ) == VIEW_OBLIQUE
    assert style.projection == PROJECTION_ORTHO
    assert style.face_color == SWARM_FACE_BLUE                        # oblique does not change the face style


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_style_is_constant_across_frames
#
# Description:
#
#   The swarm style is the SAME for every frame (no keyframe schedule). Because the swarm has a single non-scheduled
#   style, style(frame) returns an equal StyleState for any frame index (frame is unused), unlike the cinematic
#   per-band schedule.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_style_is_constant_across_frames ():

    # The swarm style is the same for every frame (no keyframe schedule).

    scene = _fresh_scene ( frames = 4 )

    assert scene.style ( 1 ) == scene.style ( 250 ) == scene.style ( 600 )

#====================================================================================================
# Test group 6 - CONSTANT-STEP GRID REUSE via the real BaseScene loop + STUB renderer.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_constant_step_reuses_one_grid_object_through_the_loop
#
# Description:
#
#   Through the real BaseScene loop, the constant 0.25 step reuses ONE grid object for all frames. The swarm step is
#   constant, so BaseScene builds the 49^3 grid once and reuses it. The grid-recording stub captures the live
#   field.grid OBJECT each frame (kept alive, so identity is reliable - a raw id would be reused after a rebuilt grid is
#   freed); a correct (caching) loop yields exactly ONE distinct object. A loop that rebuilt the grid every frame would
#   yield frames distinct objects. Frame count kept tiny (the swarm grid is the dominant per-frame cost).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_constant_step_reuses_one_grid_object_through_the_loop ():

    # Through the real BaseScene loop, the constant 0.25 step reuses one grid object for all frames.

    frames = 4

    stub  = GridRecordingStubRenderer ()
    scene = SwarmScene ( stub, _swarm_config ( frames = frames ) )
    stub.bind_scene ( scene )

    rendered = scene.run ()

    assert rendered == frames
    assert len ( stub.recorded_grids ) == frames

    # Exactly one grid object across all frames, compared by IDENTITY (the objects are kept alive).

    first_grid = stub.recorded_grids [ 0 ]

    assert all ( grid is first_grid for grid in stub.recorded_grids )
    assert len ( { id ( grid ) for grid in stub.recorded_grids } ) == 1


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_loop_applies_the_single_swarm_style_and_renders_the_budget
#
# Description:
#
#   Running the real BaseScene loop with a stub applies the single swarm style each frame and renders exactly the frame
#   budget. For a short run the styles / views the stub recorded must each equal scene.style(frame) (the constant swarm
#   style); set_mesh runs once per frame, so the recorded counts equal the budget.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_loop_applies_the_single_swarm_style_and_renders_the_budget ():

    # Running the real BaseScene loop with a stub applies the single swarm style each frame and renders the budget.

    frames = 3

    stub  = StubRenderer ()
    scene = SwarmScene ( stub, _swarm_config ( frames = frames ) )

    rendered = scene.run ()

    assert rendered == frames
    assert stub.start_count == 1
    assert stub.close_count == 1
    assert stub.render_count == frames
    assert len ( stub.styles_seen ) == frames
    assert len ( stub.views_seen ) == frames

    expected_style = swarm_style ( False, False )

    for frame_index in range ( frames ):

        assert stub.styles_seen [ frame_index ] == expected_style, f"frame {frame_index + 1}: style"
        assert tuple ( stub.views_seen [ frame_index ] ) == VIEW_FRONT, f"frame {frame_index + 1}: view"

#====================================================================================================
# Test group 7 - HUD LABEL verbatim form (OPTIONAL pi-labelled HUD).
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_hud_label_zero_has_space_inside_pi_but_none_before_number
#
# Description:
#
#   hud_label(0.0) == "\pi =0" - a space INSIDE "\pi =" but NONE before the number. The MATLAB label is
#   strcat ( '\pi =', ' ', num2str ( T(1), 3 ) ). MATLAB strcat strips trailing whitespace from each char argument, so
#   the lone ' ' is DROPPED, leaving the space that is INSIDE "\pi =" but no separator before the number. num2str(0,3)
#   is '0'.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_hud_label_zero_has_space_inside_pi_but_none_before_number ():

    # hud_label(0.0) == "\pi =0" - a space inside "\pi =" but none before the number.

    label = SwarmScene.hud_label ( 0.0 )

    assert label == "\\pi =0"
    assert " =" in label                                             # the space is inside "\pi ="
    assert "= " not in label                                         # ... but there is NO space before the number


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_hud_label_uses_three_significant_digits
#
# Description:
#
#   hud_label formats the value with 3 significant digits (MATLAB num2str(x, 3)). The practical Python equivalent of
#   MATLAB num2str(x, 3) is f"{x:.3g}": num2str(0.000383495, 3) is '0.000383'. So
#   hud_label(0.000383495) == "\pi =0.000383".
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_hud_label_uses_three_significant_digits ():

    # hud_label formats the value with 3 significant digits (MATLAB num2str(x, 3)).

    assert SwarmScene.hud_label ( 0.000383495 ) == "\\pi =0.000383"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_hud_label_is_not_divided_by_pi
#
# Description:
#
#   hud_label prints the RAW T(1) value, NOT divided by pi (faithfully reproducing the MATLAB mislabel). Despite the
#   "\pi =" prefix the number is the raw angle value, not T(1)/pi. For T(1) == pi the printed number is
#   num2str(pi, 3) == '3.14' (NOT '1'), proving no division by pi.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_hud_label_is_not_divided_by_pi ():

    # hud_label prints the raw T(1) value, not divided by pi (faithfully reproducing the MATLAB mislabel).

    label = SwarmScene.hud_label ( math.pi )

    assert label == "\\pi =3.14"                                     # 3 sig-digits of pi, NOT 1 (pi/pi)
    assert label != "\\pi =1"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_hud_label_uses_pre_increment_value_consistent_with_field
#
# Description:
#
#   Wiring hud_label to the scene's pre-increment T(1) reproduces the per-frame label sequence (the label uses the same
#   pre-increment T as the field). Frame 1's label is "\pi =0" (T starts 0); after one advance T(1) == pi/8192, so the
#   next label is num2str(pi/8192, 3) -> "\pi =0.000383". The label tracks the SAME pre-increment angle vector the field
#   was built from, frame for frame.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_hud_label_uses_pre_increment_value_consistent_with_field ():

    # Wiring hud_label to the scene's pre-increment T(1) reproduces the per-frame label sequence.

    scene = _fresh_scene ( frames = 4 )

    # Frame 1: the pre-increment T(1) is 0.

    assert SwarmScene.hud_label ( float ( scene._t_vec [ 0 ] ) ) == "\\pi =0"

    # Advance once (as BaseScene does AFTER the field is built); the next frame's T(1) is pi/8192.

    scene.advance_time ()

    assert SwarmScene.hud_label ( float ( scene._t_vec [ 0 ] ) ) == "\\pi =0.000383"

#====================================================================================================
# Test group 9 - END-TO-END REAL RENDERER (GL, SKIPPABLE): a real offscreen MP4 is produced.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_end_to_end_real_renderer_writes_mp4
#
# Description:
#
#   With the REAL IsosurfaceRenderer offscreen, the swarm scene produces a non-trivial MP4. This is the ONLY
#   GL-dependent test (gated on gl_available); it wires the full path end to end - advanced angle vector ->
#   real field -> real contour -> real renderer -> real MP4 - for a SHORT 2-frame run and asserts the file exists and
#   is > ~1 KB (a real H.264 stream, not an empty container). The swarm's 49^3 grid is heavy, so the run is kept TINY.
#   Output goes to tmp_path. Structure, not pixels, is the contract.
#
# Arguments:
#
#   gl_available : Session-scoped GL probe fixture; skips this test when offscreen GL is unavailable.
#   tmp_path     : pytest temporary directory the MP4 is written to.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_end_to_end_real_renderer_writes_mp4 ( gl_available, tmp_path ):

    # With the real IsosurfaceRenderer offscreen, the swarm scene produces a non-trivial MP4.

    frames     = 2
    movie_path = tmp_path / "swarm_loop.mp4"

    config = AppConfig.for_scene ( "swarm" ).with_overrides (
        offscreen   = True,
        frames      = frames,
        movie_path  = str ( movie_path ),
        window_size = ( 200, 200 ),
        fps         = 12,
    )

    renderer = IsosurfaceRenderer ( config )
    scene    = SwarmScene ( renderer, config )

    rendered = scene.run ()

    assert rendered == frames
    assert movie_path.exists ()
    assert os.path.getsize ( movie_path ) > 1024

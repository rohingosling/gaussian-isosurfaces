#-----------------------------------------------------------------------------------------------------------------------
# Module:  test_cinematic_scene.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Independent acceptance suite for gaussian_isosurfaces.scenes.cinematic.
#
#   This module exercises the PUBLIC behaviour of CinematicScene - the five abstract per-frame hooks and the cross-frame
#   threading the scene drives through BaseScene.run - but DERIVES every expected value independently (orbits,
#   resolution schedule, style schedule, the stale-f3x coupling, and the --resolution override), NOT from the
#   internals of cinematic.py. If a check below disagrees with the implementation, the TEST is the oracle: the
#   load-bearing stale-f3x threading, the kf4 carry-over, and the kf4 style / resolution operator MISMATCH are asserted
#   faithfully and are never weakened to make a buggy implementation pass.
#
#   Where the expectations come from:
#
#   - STALE f3x THREADING: motion.cinematic_centers is STATELESS - it reads the PREVIOUS frame's f3x (0.0 before
#     frame 1) for f1z and returns THIS frame's f3x. The scene threads that forward. The test reproduces the thread
#     INDEPENDENTLY (its own previous_f3x + its own t_vec += 2*pi/150) and asserts the scene's per-frame centres equal
#     that reference. The motion math itself is a trusted primitive and is imported, but the CROSS-FRAME advancement is
#     re-implemented here, not copied from the scene.
#
#   - STYLE BANDS: the seven-band schedule (wireframe / blue-Phong / oblique switch / red-Phong / axis-off) is encoded
#     INDEPENDENTLY in this file, NOT by calling resolve_style. The kf4 operator is frame >= kf4, so the style is
#     already red / Phong at frame 1000.
#
#   - RESOLUTION SCHEDULE: the per-band step (2.0 / 1.0 / 0.75) plus the kf4 carry-over (frame 1000 -> 1.0, frame
#     1001 -> 0.75 via the frame > kf4 operator) is encoded INDEPENDENTLY here as a sequential-if cascade. The kf4
#     style / resolution operator MISMATCH (style red at 1000 while resolution is still step 1.0) is asserted at the
#     SCENE level.
#
#   - --resolution OVERRIDE: a constant resolution_step beats the per-band schedule for every frame regardless of band.
#
#   - ADVANCE ORDERING (driven through the real BaseScene loop): the per-frame schedule the renderer actually saw equals
#     scene.style(frame) for the same frames.
#
#   Testing strategy:
#
#   - The scene-logic (hooks + threading) is GL-free, so a recording STUB renderer (StubRenderer, no OpenGL, mirroring
#     the stub in tests/test_scene_base.py) drives the loop test. Hook tests call the hooks directly. A FRESH scene is
#     built for each independent-threading reference because centers carries per-frame state (_previous_f3x).
#   - ONE end-to-end test uses the REAL IsosurfaceRenderer offscreen + an MP4 in tmp_path; it is the only GL-dependent
#     test and is gated on a session-scoped gl_available probe. Every other test runs UNCONDITIONALLY (no GL). All movie
#     outputs go to pytest's tmp_path.
#-----------------------------------------------------------------------------------------------------------------------

import math
import os

import numpy as np

import pytest

import pyvista as pv

from gaussian_isosurfaces.config           import AppConfig
from gaussian_isosurfaces.motion           import cinematic_centers, CINEMATIC_PHASE_INCREMENT
from gaussian_isosurfaces.renderer         import IsosurfaceRenderer
from gaussian_isosurfaces.scenes           import SCENES, BaseScene
from gaussian_isosurfaces.scenes.base      import BaseScene as BaseSceneDirect
from gaussian_isosurfaces.scenes.cinematic import CinematicScene


#-----------------------------------------------------------------------------------------------------------------------
# Independently-derived schedule constants (fps = 20).
#
# Description:
#
#   The cinematic keyframe-band boundaries kf0..kf5 = fps*10..fps*60. At fps 20 these are 200, 400, 600, 800, 1000,
#   1200. They are recomputed here from the boundary formula (NOT imported from style.py) so the style / resolution
#   expectations below are an independent oracle.
#-----------------------------------------------------------------------------------------------------------------------

FPS = 20

KF0 = FPS * 10                                            # 200
KF1 = FPS * 20                                            # 400
KF2 = FPS * 30                                            # 600
KF3 = FPS * 40                                            # 800
KF4 = FPS * 50                                            # 1000
KF5 = FPS * 60                                            # 1200

# Colours the style schedule itself selects (RGB triples in 0..1, the MATLAB literals).

WIREFRAME_EDGE_WHITE = ( 1.0, 1.0, 1.0 )
SHADED_FACE_BLUE     = ( 0.0, 0.0, 1.0 )
SHADED_FACE_RED      = ( 1.0, 0.0, 0.0 )

# Camera views (azimuth, elevation) in degrees (oblique elevation is 45/2 = 22.5).

VIEW_FRONT   = ( 0.0, 0.0 )
VIEW_OBLIQUE = ( 45.0, 22.5 )

# The phase increment ti = 2*pi/150 recomputed independently of the motion module constant.

EXPECTED_PHASE_INCREMENT = 2.0 * math.pi / 150.0


#-----------------------------------------------------------------------------------------------------------------------
# Class: StubRenderer
#
# Description:
#
#   A GL-free recording stand-in for renderer.IsosurfaceRenderer, mirroring the stub in tests/test_scene_base.py. It
#   implements exactly the renderer methods BaseScene.run () calls:
#
#   - per-frame: set_mesh, set_camera, set_axes, render, write_frame
#   - lifecycle: start, open_movie, show_interactive, close
#   - stop: requested_stop property, on_key
#
#   It RECORDS the per-frame styles and views so the schedule the loop applied can be confirmed WITHOUT OpenGL.
#   requested_stop never rises (offscreen there are no key events), so the frame budget is the authoritative stop.
#
# Attributes:
#
#   styles_seen   : The per-frame style objects handed to set_mesh, in order.
#   views_seen    : The per-frame camera views handed to set_camera, in order.
#   start_count   : Lifecycle tally; a complete run is start..close.
#   close_count   : Lifecycle tally; a complete run is start..close.
#   render_count  : Lifecycle tally; a complete run is start..close.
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

    #-------------------------------------------------------------------------------------------------------------------
    # Lifecycle.
    #-------------------------------------------------------------------------------------------------------------------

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
    #   Self (the real renderer returns self).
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
    #   path : The movie output path (unused; accepted for interface completeness).
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def open_movie ( self, path ):
        """Accept a movie path (no recording is exercised by the loop test; present for completeness)."""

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
        """Accept the live-window open (interactive runs only; present for completeness)."""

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

    #-------------------------------------------------------------------------------------------------------------------
    # Per-frame pipeline.
    #-------------------------------------------------------------------------------------------------------------------

    #-------------------------------------------------------------------------------------------------------------------
    # Function: set_mesh
    #
    # Description:
    #
    #   Record one mesh placement; the style drives the per-frame schedule assertions.
    #
    # Arguments:
    #
    #   mesh  : The per-frame mesh (unused; accepted for interface completeness).
    #   style : The per-frame style object recorded for the schedule assertions.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def set_mesh ( self, mesh, style ):

        # Record one mesh placement; the style drives the per-frame schedule assertions.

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
    #   view : The per-frame camera view (the style's view tuple) recorded for the schedule assertions.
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
    #   style : The frame's style (unused; accepted for interface completeness).
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def set_axes ( self, style ):
        """Accept one axes update for the frame's style (no assertion needs the raw call)."""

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
        """Accept one streamed frame (only called when config.movie_path is set)."""

    #-------------------------------------------------------------------------------------------------------------------
    # Stop flag (ESC / window-close); never rises in these tests (offscreen, no key events).
    #-------------------------------------------------------------------------------------------------------------------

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
# Independent oracles for the resolution / style schedules (NOT copied from style.py / cinematic.py).
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: _expected_resolution_step
#
# Description:
#
#   Independently compute the resolution step for a 1-based frame (fps 20). Reproduces the MATLAB sequential-if cascade
#   from first principles (NOT by calling cinematic_resolution_step), including the REQUIRED kf4 carry-over: at
#   frame == kf4 (1000) NO band assigns (the kf3 <= frame < kf4 band ended with < kf4 and the final band uses the STRICT
#   frame > kf4), so the value carried over from the kf3..kf4-1 band - which is 1.0 - is what frame 1000 renders at.
#   Frame 1001 renders at 0.75 (the frame > kf4 band fires).
#
# Arguments:
#
#   frame : 1-based frame counter.
#
# Returns:
#
#   The resolution step (one of 2.0, 1.0, or 0.75) for the frame.
#-----------------------------------------------------------------------------------------------------------------------

def _expected_resolution_step ( frame ):

    # Independently compute the resolution step for a 1-based frame (fps 20).

    # Carry-over seed = the value left behind by the kf3 <= frame < kf4 band (1.0), which persists at
    # the kf4 hole because neither the band-below nor the strict frame > kf4 band assigns at frame kf4.

    step = 1.0

    if frame < KF0:
        step = 2.0
    if ( frame >= KF0 ) and ( frame < KF1 ):
        step = 1.0
    if ( frame >= KF1 ) and ( frame < KF3 ):
        step = 0.75
    if ( frame >= KF3 ) and ( frame < KF4 ):
        step = 1.0
    if frame > KF4:
        step = 0.75

    # Return to caller.

    return step


#-----------------------------------------------------------------------------------------------------------------------
# Function: _expected_style_attributes
#
# Description:
#
#   Independently compute the style band attributes for a 1-based frame (fps 20). Reproduces the seven-band schedule
#   directly (NOT by calling resolve_style). The kf4 operator is frame >= kf4 (style is already red / Phong at frame
#   1000); the final band frame >= kf5 turns the axis OFF. Returns a dict of the load-bearing attributes the renderer
#   applies (face / edge / lighting / view / axis), so a test can compare field by field against the scene's resolved
#   StyleState.
#
# Arguments:
#
#   frame : 1-based frame counter.
#
# Returns:
#
#   A dict with keys wireframe, face_color, edge_color, lighting, view, grid, axis, projection.
#-----------------------------------------------------------------------------------------------------------------------

def _expected_style_attributes ( frame ):

    # Independently compute the style band attributes for a 1-based frame (fps 20).

    # Defaults common to every cinematic band: grid on and perspective projection.

    grid       = True
    projection = "perspective"

    if frame < KF0 or frame < KF1:

        # Bands 1-2 (frames 1 .. kf1-1): wireframe, white edge, lighting off, front view, axis on.

        return {
            "wireframe": True,
            "face_color": None,
            "edge_color": WIREFRAME_EDGE_WHITE,
            "lighting": False,
            "view": VIEW_FRONT,
            "grid": grid,
            "axis": True,
            "projection": projection,
        }

    if frame < KF2:

        # Band 3 (kf1 .. kf2-1): solid blue Phong, front view, axis on.

        return {
            "wireframe": False,
            "face_color": SHADED_FACE_BLUE,
            "edge_color": None,
            "lighting": True,
            "view": VIEW_FRONT,
            "grid": grid,
            "axis": True,
            "projection": projection,
        }

    if frame < KF3:

        # Band 4 (kf2 .. kf3-1): solid blue Phong, OBLIQUE view (the camera switch at kf2 = 600).

        return {
            "wireframe": False,
            "face_color": SHADED_FACE_BLUE,
            "edge_color": None,
            "lighting": True,
            "view": VIEW_OBLIQUE,
            "grid": grid,
            "axis": True,
            "projection": projection,
        }

    if frame < KF4:

        # Band 5 (kf3 .. kf4-1): wireframe, white edge, lighting off, oblique view, axis on.

        return {
            "wireframe": True,
            "face_color": None,
            "edge_color": WIREFRAME_EDGE_WHITE,
            "lighting": False,
            "view": VIEW_OBLIQUE,
            "grid": grid,
            "axis": True,
            "projection": projection,
        }

    if frame < KF5:

        # Band 6 (kf4 .. kf5-1): solid RED Phong, oblique view, axis still on. The ``frame >= kf4``
        # reach (this band begins at kf4 = 1000) is the operator that diverges from the resolution
        # schedule at frame 1000 (style red / Phong, resolution still step 1.0).

        return {
            "wireframe": False,
            "face_color": SHADED_FACE_RED,
            "edge_color": None,
            "lighting": True,
            "view": VIEW_OBLIQUE,
            "grid": grid,
            "axis": True,
            "projection": projection,
        }

    # Band 7 (frame >= kf5 = 1200): solid red Phong, oblique view, axis OFF (the final band).

    return {
        "wireframe": False,
        "face_color": SHADED_FACE_RED,
        "edge_color": None,
        "lighting": True,
        "view": VIEW_OBLIQUE,
        "grid": grid,
        "axis": False,
        "projection": projection,
    }


#-----------------------------------------------------------------------------------------------------------------------
# Function: _assert_style_matches_expectations
#
# Description:
#
#   Assert a resolved StyleState matches the independent style-band oracle for frame.
#
# Arguments:
#
#   style : The style.StyleState produced by scene.style(frame).
#   frame : The 1-based frame counter the style was resolved for.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def _assert_style_matches_expectations ( style, frame ):

    # Assert a resolved StyleState matches the independent style-band oracle for frame.

    expected = _expected_style_attributes ( frame )

    assert style.wireframe == expected [ "wireframe" ], f"frame {frame}: wireframe"
    assert style.face_color == expected [ "face_color" ], f"frame {frame}: face_color"
    assert style.edge_color == expected [ "edge_color" ], f"frame {frame}: edge_color"
    assert style.lighting == expected [ "lighting" ], f"frame {frame}: lighting"
    assert tuple ( style.view ) == expected [ "view" ], f"frame {frame}: view"
    assert style.grid == expected [ "grid" ], f"frame {frame}: grid"
    assert style.axis == expected [ "axis" ], f"frame {frame}: axis"
    assert style.projection == expected [ "projection" ], f"frame {frame}: projection"


#-----------------------------------------------------------------------------------------------------------------------
# Independent stale-f3x threading reference.
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: _threaded_reference_centers
#
# Description:
#
#   Reproduce the cinematic per-frame centres for the first n_frames frames INDEPENDENTLY. Threads
#   motion.cinematic_centers exactly as BaseScene drives the scene: previous_f3x starts 0.0, t_vec starts [0,0,0,0,0];
#   per frame the centres are evaluated, this frame's f3x becomes the next frame's previous_f3x (the stale read), and
#   THEN the phase vector advances by 2*pi/150 (the advance-after-build ordering: the increment shows up on the NEXT
#   frame). The motion math is a trusted primitive; only the cross-frame thread is re-implemented.
#
# Arguments:
#
#   n_frames            : Number of frames to generate (1-based, frames 1 .. n_frames).
#   thread_previous_f3x : When True (the default) thread the previous frame's f3x forward (the CORRECT stale coupling).
#                         When False, keep previous_f3x pinned at 0.0 for every frame (a WRONG no-threading reference,
#                         used to prove the threading is actually happening).
#
# Returns:
#
#   A list of (5, 3) ndarrays, one per frame, in frame order.
#-----------------------------------------------------------------------------------------------------------------------

def _threaded_reference_centers ( n_frames, thread_previous_f3x = True ):

    # Reproduce the cinematic per-frame centres for the first n_frames frames INDEPENDENTLY.

    t_vec        = np.zeros ( 5 )
    previous_f3x = 0.0
    centers      = []

    for _ in range ( n_frames ):

        # Evaluate this frame reading the (possibly stale) previous f3x, then thread it forward.

        frame_result = cinematic_centers ( t_vec, previous_f3x )
        centers.append ( frame_result.centers )

        if thread_previous_f3x:

            previous_f3x = frame_result.f3x

        # Advance the phases AFTER the field was built: the increment shows up on N+1.

        t_vec = t_vec + EXPECTED_PHASE_INCREMENT

    # Return the per-frame centres to the caller.

    return centers


#-----------------------------------------------------------------------------------------------------------------------
# Function: _drive_scene_centers
#
# Description:
#
#   Drive a scene's centers / advance_time hooks the way BaseScene does, for n_frames. BaseScene calls centers(frame)
#   exactly once per frame, BEFORE advance_time; centers carries per-frame state (the threaded _previous_f3x), so the
#   call order is load-bearing and is reproduced here exactly (centers then advance_time, once per 1-based frame). No
#   renderer is touched.
#
# Arguments:
#
#   scene    : A freshly-constructed CinematicScene (its threading state must be pristine).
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
# Config / scene helpers.
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: _cinematic_config
#
# Description:
#
#   Build an offscreen cinematic config with a chosen frame budget (and optional overrides).
#
# Arguments:
#
#   frames      : The frame budget (config.frames).
#   **overrides : Extra with_overrides keys (e.g. resolution_step, movie_path).
#
# Returns:
#
#   A frozen config.AppConfig for the cinematic scene with the given overrides.
#-----------------------------------------------------------------------------------------------------------------------

def _cinematic_config ( frames, **overrides ):

    # Build an offscreen cinematic config with a chosen frame budget (and optional overrides).

    return AppConfig.for_scene ( "cinematic" ).with_overrides (
        offscreen = True,
        frames    = frames,
        **overrides,
    )


#-----------------------------------------------------------------------------------------------------------------------
# Function: _fresh_scene
#
# Description:
#
#   Construct a fresh CinematicScene over a stub renderer and an offscreen cinematic config. A FRESH scene is essential
#   for any independent-threading reference because centers mutates _previous_f3x (the stale read carried forward); a
#   reused scene would start mid-thread.
#
# Arguments:
#
#   frames      : The frame budget for the config.
#   **overrides : Extra config overrides.
#
# Returns:
#
#   A new CinematicScene whose threading / phase state is pristine.
#-----------------------------------------------------------------------------------------------------------------------

def _fresh_scene ( frames = 6, **overrides ):

    # Construct a fresh CinematicScene over a stub renderer and an offscreen cinematic config.

    return CinematicScene ( StubRenderer (), _cinematic_config ( frames, **overrides ) )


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
# Test group 7 - REGISTRY: 'cinematic' maps to CinematicScene, which is a BaseScene subclass.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_registry_maps_cinematic_to_cinematic_scene
#
# Description:
#
#   SCENES['cinematic'] is CinematicScene, a subclass of BaseScene. The CLI --scene selector resolves a name to a class
#   through SCENES, so the 'cinematic' entry must be registered. The re-exported BaseScene must be the very class
#   defined in scenes.base.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_registry_maps_cinematic_to_cinematic_scene ():

    # SCENES['cinematic'] is CinematicScene, a subclass of BaseScene.

    assert isinstance ( SCENES, dict )
    assert SCENES [ "cinematic" ] is CinematicScene
    assert issubclass ( CinematicScene, BaseScene )
    assert BaseScene is BaseSceneDirect
    assert issubclass ( SCENES [ "cinematic" ], BaseSceneDirect )

#====================================================================================================
# Test group 5 - default_config + variance.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_default_config_carries_the_cinematic_defaults
#
# Description:
#
#   CinematicScene.default_config() returns the authoritative cinematic defaults: half-extent 8.0, variance 1.25, fps
#   20, frames 1200, the per-band resolution schedule (resolution_step is None), isovalue 0.5, green grid [0, 0.75, 0],
#   perspective projection, and a black background.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_default_config_carries_the_cinematic_defaults ():

    # CinematicScene.default_config() returns the authoritative cinematic defaults.

    config = CinematicScene.default_config ()

    assert isinstance ( config, AppConfig )
    assert config.scene == "cinematic"
    assert config.half_extent == 8.0
    assert config.variance == 1.25
    assert config.fps == 20
    assert config.frames == 1200
    assert config.resolution_step is None                            # None -> per-band schedule
    assert config.isovalue == 0.5
    assert config.contour_backend == "vtk"
    assert config.grid_color == ( 0.0, 0.75, 0.0 )
    assert config.projection == "perspective"
    assert config.background_color == "black"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_variance_is_constant_one_point_two_five
#
# Description:
#
#   variance(frame) is the constant 1.25 for every frame (v = 1.25). The cinematic variance is fixed (it does not vary
#   with the keyframe schedule), so a representative frame in each band must return exactly config.variance == 1.25.
#
# Arguments:
#
#   frame : The 1-based frame counter (parametrized across bands).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( "frame", [ 1, 200, 600, 1000, 1200 ] )
def test_variance_is_constant_one_point_two_five ( frame ):

    # variance(frame) is the constant 1.25 for every frame (v = 1.25).

    scene = _fresh_scene ( frames = 6 )

    assert scene.variance ( frame ) == 1.25

#====================================================================================================
# Test group 1 - STALE f3x THREADING (the crux).
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_centers_match_independent_threaded_reference
#
# Description:
#
#   The scene's per-frame centres equal an INDEPENDENT threaded reference. Driving the scene the way BaseScene does
#   (centers(frame) then advance_time(), once per frame) must reproduce, frame for frame, a reference that threads
#   cinematic_centers by hand: previous_f3x starts 0.0, t_vec starts all-zero and advances by 2*pi/150 AFTER each
#   frame's centres are taken, with this frame's f3x becoming the next frame's previous_f3x. A fresh scene is used so
#   its threading state is pristine.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_centers_match_independent_threaded_reference ():

    # The scene's per-frame centres equal an INDEPENDENT threaded reference.

    n_frames = 8

    scene    = _fresh_scene ( frames = n_frames )
    produced = _drive_scene_centers ( scene, n_frames )
    expected = _threaded_reference_centers ( n_frames, thread_previous_f3x = True )

    assert len ( produced ) == n_frames

    for frame_index, ( got, want ) in enumerate ( zip ( produced, expected ), start = 1 ):

        assert got.shape == ( 5, 3 ), f"frame {frame_index}: centres shape"
        np.testing.assert_allclose (
            got,
            want,
            rtol    = 0.0,
            atol    = 1e-12,
            err_msg = f"frame {frame_index}: centres differ from the independent threaded reference",
        )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_frame_one_f1z_is_zero_from_stale_zero_f3x
#
# Description:
#
#   Frame 1's f1z is exactly 0: previous_f3x is 0.0 and t1 is 0, so f1z = (0 + r1/2) * sin(t1/3) = sin(0) = 0. The stale
#   read on the very first frame uses the seed value 0.0; combined with the all-zero phase vector this pins f1z (centre
#   row 1, column z / index 2) to 0. This is the first-frame boundary of the stale coupling and MUST hold exactly.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_frame_one_f1z_is_zero_from_stale_zero_f3x ():

    # Frame 1's f1z is exactly 0: previous_f3x is 0.0 and t1 is 0, so f1z = (0 + r1/2) * sin(t1/3) = sin(0) = 0.

    scene  = _fresh_scene ( frames = 2 )
    frame1 = np.asarray ( scene.centers ( 1 ), dtype = float )

    # Row 1 = f1 = [f1x, f1y, f1z]; index 2 is f1z.

    assert frame1 [ 1, 2 ] == 0.0


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_stale_f3x_thread_first_bites_at_frame_three
#
# Description:
#
#   The stale f3x thread first changes f1z at frame 3, reading frame 2's non-zero f3x. A CORRECTLY threaded scene must
#   differ from a WRONG no-threading reference (which keeps previous_f3x = 0.0 every frame) as soon as a non-zero f3x
#   has been produced and then consumed:
#
#   - Frame 1's f3x is exactly 0 (t3 == 0 => sin(0) == 0), so frame 2 (which reads frame 1's f3x) is identical either
#     way.
#   - Frame 2's f3x is non-zero, so frame 3 (which reads it) is the FIRST frame where the thread bites.
#   - The DISCRIMINATING assertion is therefore frame 3: it must differ from the no-threading reference AND match the
#     threaded one. (Frames 1-2 alone would pass even a buggy no-threading implementation, so they cannot discriminate.)
#
#   This pins the exact divergence point and proves the scene threads the previous frame's f3x rather than re-seeding
#   0.0.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_stale_f3x_thread_first_bites_at_frame_three ():

    # The stale f3x thread first changes f1z at frame 3, reading frame 2's non-zero f3x.

    n_frames = 3

    scene    = _fresh_scene ( frames = n_frames )
    produced = _drive_scene_centers ( scene, n_frames )

    threaded     = _threaded_reference_centers ( n_frames, thread_previous_f3x = True )
    no_threading = _threaded_reference_centers ( n_frames, thread_previous_f3x = False )

    # Frame 1's f3x is exactly 0 (t3 == 0), so frame 2 is identical under both reference variants.

    frame1_f3x = float ( produced [ 0 ] [ 3, 0 ] )                   # row 3 = f3, col 0 = f3x (frame 1)
    frame2_f3x = float ( produced [ 1 ] [ 3, 0 ] )                   # frame 2's f3x (the value frame 3 reads)

    assert frame1_f3x == 0.0, "frame 1 f3x is 0 (t3 == 0 => sin(0))"
    assert frame2_f3x != 0.0, "precondition: frame 2's f3x must be non-zero so frame 3's thread bites"

    np.testing.assert_allclose ( threaded [ 0 ], no_threading [ 0 ], rtol = 0.0, atol = 1e-12 )  # frame 1 same
    np.testing.assert_allclose ( threaded [ 1 ], no_threading [ 1 ], rtol = 0.0, atol = 1e-12 )  # frame 2 same

    # The SCENE matches the correctly-threaded reference at frame 3 ...

    np.testing.assert_allclose ( produced [ 2 ], threaded [ 2 ], rtol = 0.0, atol = 1e-12 )

    # ... and frame 3's f1z DIFFERS from the wrong no-threading version (the stale frame-2 f3x bites).

    assert produced [ 2 ] [ 1, 2 ] != no_threading [ 2 ] [ 1, 2 ], "frame 3 f1z must use the stale frame-2 f3x"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_centers_threading_is_per_scene_state_fresh_scene_resets
#
# Description:
#
#   The threaded _previous_f3x is PER-SCENE state: a fresh scene restarts the thread. A scene already driven several
#   frames has a non-zero previous_f3x; a brand-new scene must restart from the seed 0.0, so its frame-1 centres equal
#   the independent frame-1 reference exactly. This guards against accidental module-level (shared) state in the
#   threading.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_centers_threading_is_per_scene_state_fresh_scene_resets ():

    # The threaded _previous_f3x is PER-SCENE state: a fresh scene restarts the thread.

    # Drive one scene a few frames (advancing its internal thread).

    warmed = _fresh_scene ( frames = 6 )
    _drive_scene_centers ( warmed, 6 )

    # A brand-new scene must restart the thread from 0.0.

    fresh         = _fresh_scene ( frames = 1 )
    fresh_frame1  = np.asarray ( fresh.centers ( 1 ), dtype = float )
    reference_one = _threaded_reference_centers ( 1, thread_previous_f3x = True ) [ 0 ]

    np.testing.assert_allclose ( fresh_frame1, reference_one, rtol = 0.0, atol = 1e-12 )

#====================================================================================================
# Test group 2 - STYLE BANDS incl. the kf4 OPERATOR.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_style_bands_match_spec_table
#
# Description:
#
#   style(frame) matches the band schedule at every representative + boundary frame. The frames cover each band and its
#   boundaries (kf0..kf5 = 200..1200 at fps 20): wireframe / white edge bands, the blue-Phong band, the oblique camera
#   switch at kf2 = 600, the wireframe band (kf3..kf4-1), the RED-Phong band from kf4 = 1000 (the frame >= kf4
#   operator), and the axis-off final band at frame >= kf5 = 1200. Compared field by field against the INDEPENDENT
#   oracle.
#
# Arguments:
#
#   frame : The 1-based frame counter (parametrized across bands and boundaries).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize (
    "frame",
    [ 1, 199, 200, 399, 400, 599, 600, 799, 800, 999, 1000, 1001, 1199, 1200 ],
)
def test_style_bands_match_spec_table ( frame ):

    # style(frame) matches the band schedule at every representative + boundary frame.

    scene = _fresh_scene ( frames = 6 )

    _assert_style_matches_expectations ( scene.style ( frame ), frame )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_style_frame_1000_is_red_phong_oblique
#
# Description:
#
#   style(1000) is solid RED + lighting on + oblique view (frame >= kf4). Frame 1000 == kf4 is the load-bearing
#   boundary: the STYLE schedule uses frame >= kf4, so at exactly 1000 the style is already red / Phong (this is the
#   half of the deliberate kf4 mismatch that the resolution schedule does NOT share). View is the oblique (45, 22.5).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_style_frame_1000_is_red_phong_oblique ():

    # style(1000) is solid RED + lighting on + oblique view (frame >= kf4).

    scene = _fresh_scene ( frames = 6 )
    style = scene.style ( 1000 )

    assert style.face_color == SHADED_FACE_RED
    assert style.lighting is True
    assert style.wireframe is False
    assert tuple ( style.view ) == VIEW_OBLIQUE
    assert style.axis is True                                  # axis still on until kf5 = 1200


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_style_axis_turns_off_at_kf5
#
# Description:
#
#   The axis is ON through frame 1199 and OFF from frame 1200 = kf5 onward (the final band). The final band (frame >=
#   kf5) is the only one with axis off; the colour / lighting / view stay red / Phong / oblique. The boundary is exact:
#   1199 on, 1200 off.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_style_axis_turns_off_at_kf5 ():

    # The axis is ON through frame 1199 and OFF from frame 1200 = kf5 onward (the final band).

    scene = _fresh_scene ( frames = 6 )

    assert scene.style ( 1199 ).axis is True
    assert scene.style ( 1200 ).axis is False
    assert scene.style ( 1200 ).face_color == SHADED_FACE_RED        # still red in the final band


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_style_camera_switches_to_oblique_at_kf2
#
# Description:
#
#   The camera switches from front (0,0) to oblique (45, 22.5) at frame kf2 = 600. Frame 599 (still band 3, blue Phong)
#   is the front view; frame 600 (band 4) is the oblique view. The switch is exactly at the boundary.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_style_camera_switches_to_oblique_at_kf2 ():

    # The camera switches from front (0,0) to oblique (45, 22.5) at frame kf2 = 600.

    scene = _fresh_scene ( frames = 6 )

    assert tuple ( scene.style ( 599 ).view ) == VIEW_FRONT
    assert tuple ( scene.style ( 600 ).view ) == VIEW_OBLIQUE

#====================================================================================================
# Test group 3 - RESOLUTION SCHEDULE incl. the kf4 CARRY-OVER + the kf4 MISMATCH.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_resolution_schedule_matches_spec_incl_kf4_carry_over
#
# Description:
#
#   resolution_step(frame) matches the schedule, including the kf4 carry-over. The per-band steps are 2.0 / 1.0 / 0.75 /
#   1.0 / 0.75 across the kf0..kf4 boundaries; the REQUIRED carry-over is at frame 1000 = kf4, which stays at step 1.0
#   because the final band uses the STRICT frame > kf4 (frame 1001 is the first 0.75 frame). The expected values are
#   derived INDEPENDENTLY from a sequential-if cascade, not from cinematic_resolution_step.
#
# Arguments:
#
#   frame         : The 1-based frame counter (parametrized across bands and boundaries).
#   expected_step : The resolution step expected at that frame.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize (
    "frame,expected_step",
    [
        ( 1, 2.0 ),                                              # frame < kf0: coarse step 2
        ( 199, 2.0 ),                                              # last coarse frame
        ( 200, 1.0 ),                                              # kf0: step 1
        ( 399, 1.0 ),                                              # last step-1 frame before kf1
        ( 400, 0.75 ),                                              # kf1: step 0.75
        ( 799, 0.75 ),                                              # last 0.75 frame before kf3
        ( 800, 1.0 ),                                              # kf3: back to step 1
        ( 999, 1.0 ),                                              # last frame before kf4
        ( 1000, 1.0 ),                                              # kf4 CARRY-OVER: still step 1 (frame > kf4 strict)
        ( 1001, 0.75 ),                                              # frame > kf4: step 0.75
        ( 1200, 0.75 ),                                              # final band: 0.75
    ],
)
def test_resolution_schedule_matches_spec_incl_kf4_carry_over ( frame, expected_step ):

    # resolution_step(frame) matches the schedule, including the kf4 carry-over.

    scene = _fresh_scene ( frames = 6 )

    assert scene.resolution_step ( frame ) == expected_step
    assert scene.resolution_step ( frame ) == _expected_resolution_step ( frame )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_kf4_style_resolution_operator_mismatch_at_frame_1000
#
# Description:
#
#   The kf4 STYLE / RESOLUTION operator MISMATCH is observable at the SCENE level. At frame 1000 the STYLE schedule
#   (frame >= kf4) is already red / Phong while the RESOLUTION schedule (frame > kf4) is still step 1.0. The two
#   schedules use deliberately different operators and MUST NOT be unified; this asserts BOTH simultaneously on the same
#   scene + frame. Frame 1001 then has BOTH red style AND step 0.75 (the schedules realign one frame later).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_kf4_style_resolution_operator_mismatch_at_frame_1000 ():

    # The kf4 STYLE / RESOLUTION operator MISMATCH is observable at the SCENE level.

    scene = _fresh_scene ( frames = 6 )

    # Frame 1000: style is red / Phong (frame >= kf4) BUT resolution is still step 1.0 (frame > kf4).

    assert scene.style ( 1000 ).face_color == SHADED_FACE_RED
    assert scene.style ( 1000 ).lighting is True
    assert scene.resolution_step ( 1000 ) == 1.0

    # Frame 1001: the schedules realign - red style AND step 0.75.

    assert scene.style ( 1001 ).face_color == SHADED_FACE_RED
    assert scene.resolution_step ( 1001 ) == 0.75

#====================================================================================================
# Test group 4 - --resolution OVERRIDE: a constant step beats the per-band schedule.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_resolution_override_beats_per_band_schedule
#
# Description:
#
#   A constant resolution_step override (--resolution) wins for EVERY frame. With with_overrides(resolution_step=0.5)
#   the per-band schedule (which would give 2.0 / 0.75 / 1.0 at frames 1 / 500 / 1000) is entirely bypassed:
#   resolution_step(frame) is the constant 0.5 in every band, including the kf4 carry-over frame 1000. This also
#   confirms the override is read straight from the config, not the schedule.
#
# Arguments:
#
#   frame : The 1-based frame counter (parametrized across bands).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( "frame", [ 1, 500, 1000, 1200 ] )
def test_resolution_override_beats_per_band_schedule ( frame ):

    # A constant resolution_step override (--resolution) wins for EVERY frame.

    scene = _fresh_scene ( frames = 6, resolution_step = 0.5 )

    assert scene.resolution_step ( frame ) == 0.5

    # And it genuinely DIFFERS from what the per-band schedule would have produced.

    assert scene.resolution_step ( frame ) != _expected_resolution_step ( frame )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_resolution_override_none_falls_back_to_schedule
#
# Description:
#
#   With no override (resolution_step is None) the per-band schedule applies. The default cinematic config has
#   resolution_step = None, which means "use the per-band schedule". So an un-overridden scene reproduces the schedule
#   (2.0 at frame 1, 0.75 at 500), not a constant - the complement of the override test.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_resolution_override_none_falls_back_to_schedule ():

    # With no override (resolution_step is None) the per-band schedule applies.

    scene = _fresh_scene ( frames = 6 )

    assert scene.config.resolution_step is None
    assert scene.resolution_step ( 1 ) == 2.0
    assert scene.resolution_step ( 500 ) == 0.75

#====================================================================================================
# Test group 6 - ADVANCE ORDERING via the real BaseScene loop + STUB renderer.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_loop_applies_the_per_frame_schedule
#
# Description:
#
#   Running the REAL BaseScene loop with a STUB renderer applies the scene's per-frame schedule. For a SHORT run (<= 6
#   frames, all in band 1 at fps 20: coarse wireframe, front view) the styles and views the stub recorded must equal
#   scene.style(frame).* resolved INDEPENDENTLY on a fresh scene for the same 1-based frames. This confirms the loop
#   drove set_mesh / set_camera with the schedule values (not a fixed style), and rendered exactly frames frames. Frame
#   counts are kept tiny so the real sum_field + contour stay cheap (never 1200 frames).
#
# Arguments:
#
#   frames : The frame budget for the run (parametrized: 1, 4, 6).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( "frames", [ 1, 4, 6 ] )
def test_loop_applies_the_per_frame_schedule ( frames ):

    # Running the REAL BaseScene loop with a STUB renderer applies the scene's per-frame schedule.

    stub  = StubRenderer ()
    scene = CinematicScene ( stub, _cinematic_config ( frames = frames ) )

    rendered = scene.run ()

    assert rendered == frames
    assert stub.start_count == 1
    assert stub.close_count == 1
    assert stub.render_count == frames
    assert len ( stub.styles_seen ) == frames
    assert len ( stub.views_seen ) == frames

    # The recorded per-frame style / view must equal an INDEPENDENT resolve on a FRESH scene for the
    # same frames (a fresh scene avoids reading the just-run scene's mutated threading state).

    reference_scene = _fresh_scene ( frames = frames )

    for frame in range ( 1, frames + 1 ):

        expected_style = reference_scene.style ( frame )

        seen_style = stub.styles_seen [ frame - 1 ]
        seen_view  = stub.views_seen [ frame - 1 ]

        # The renderer saw the schedule-resolved style + its view for this frame.

        assert seen_style.face_color == expected_style.face_color, f"frame {frame}: face_color"
        assert seen_style.wireframe == expected_style.wireframe, f"frame {frame}: wireframe"
        assert seen_style.lighting == expected_style.lighting, f"frame {frame}: lighting"
        assert tuple ( seen_view ) == tuple ( expected_style.view ), f"frame {frame}: view"

        # Cross-check against the independent style-band oracle as well (all <=6 frames are band 1).

        _assert_style_matches_expectations ( seen_style, frame )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_loop_renders_exactly_the_frame_budget_offscreen
#
# Description:
#
#   Offscreen, the cinematic loop renders EXACTLY config.frames frames. No key events fire offscreen, so the frame
#   budget is the authoritative stop; a tiny budget keeps the real field / contour work cheap. set_mesh is called once
#   per frame, so the recorded style count equals the budget.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_loop_renders_exactly_the_frame_budget_offscreen ():

    # Offscreen, the cinematic loop renders EXACTLY config.frames frames.

    frames = 5
    stub   = StubRenderer ()
    scene  = CinematicScene ( stub, _cinematic_config ( frames = frames ) )

    rendered = scene.run ()

    assert rendered == frames
    assert len ( stub.styles_seen ) == frames

#====================================================================================================
# Test group 8 - END-TO-END REAL RENDERER (GL, SKIPPABLE): a real offscreen MP4 is produced.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_end_to_end_real_renderer_writes_mp4
#
# Description:
#
#   With the REAL IsosurfaceRenderer offscreen, the cinematic scene produces a non-trivial MP4. This is the ONLY
#   GL-dependent test (gated on gl_available); it wires the full path end to end - threaded centres -> real field
#   -> real contour -> real renderer -> real MP4 - for a SHORT 3-frame run (all band 1, coarse step) and asserts the
#   file exists and is > ~1 KB (a real H.264 stream, not an empty container). Output goes to tmp_path. The test checks
#   file structure, not pixels.
#
# Arguments:
#
#   gl_available : The session-scoped GL probe fixture; the test is skipped when offscreen GL is unavailable.
#   tmp_path     : The pytest temporary-directory fixture the MP4 is written into.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_end_to_end_real_renderer_writes_mp4 ( gl_available, tmp_path ):

    # With the REAL IsosurfaceRenderer offscreen, the cinematic scene produces a non-trivial MP4.

    frames     = 3
    movie_path = tmp_path / "cinematic_loop.mp4"

    config = AppConfig.for_scene ( "cinematic" ).with_overrides (
        offscreen   = True,
        frames      = frames,
        movie_path  = str ( movie_path ),
        window_size = ( 200, 200 ),
        fps         = 12,
    )

    renderer = IsosurfaceRenderer ( config )
    scene    = CinematicScene ( renderer, config )

    rendered = scene.run ()

    assert rendered == frames
    assert movie_path.exists ()
    assert os.path.getsize ( movie_path ) > 1024

#-----------------------------------------------------------------------------------------------------------------------
# Module:  test_renderer.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Independent acceptance suite for gaussian_isosurfaces.renderer. This module is written by an INDEPENDENT
#   VERIFIER. It exercises the PUBLIC surface of renderer.py (IsosurfaceRenderer and the pure matlab_view_vectors
#   mapping helper) but DERIVES every expected value from the MATLAB view(az, el) convention - it never copies
#   expected numbers out of the renderer's internals. The crux of the renderer is the camera mapping, so those
#   expectations are recomputed here from first principles (sin / cos of the azimuth / elevation) and cross-checked
#   against the known stated anchors.
#
#   How the camera expectations are derived:
#
#   The MATLAB zero orientation looks along -y: the camera sits on the -y side looking toward +y. az is azimuth in
#   degrees - a rotation about +z, counter-clockwise positive; el is elevation in degrees above the xy-plane. With
#   az / el in radians the canonical formulas are:
#
#       p (target -> camera)        = ( sin(az)*cos(el), -cos(az)*cos(el), sin(el) )
#       view_direction (cam -> tgt) = -p = ( -sin(az)*cos(el),  cos(az)*cos(el), -sin(el) )
#       up                          = ( -sin(az)*sin(el),  cos(az)*sin(el),  cos(el) )
#
#   These are implemented INDEPENDENTLY here (_expected_view_vectors) and asserted against the known anchors:
#
#   - view(0,0)    -> direction (0,+1,0), up (0,0,1).
#   - view(90,0)   -> direction (-1,0,0).
#   - view(0,90)   -> up (0,1,0).
#   - view(45,22.5) -> direction ~ (-0.6533, 0.6533, -0.3827), up ~ (-0.2706, 0.2706, 0.9239).
#
#   PyVista's camera.direction is the viewing direction (camera -> focal), i.e. -p exactly, so the LIVE camera tests
#   assert against view_direction.
#
#   GL robustness (offscreen rendering works in this environment, but CI may be GL-less):
#
#   The CAMERA-VECTOR tests use ONLY matlab_view_vectors (pure trig, no GL) and run UNCONDITIONALLY - they are the crux
#   and must never be skipped. Every render-dependent test depends on the gl_available fixture, which tries to build a
#   tiny offscreen Plotter and screenshot a sphere; if that raises, those tests pytest.skip with a clear reason rather
#   than failing on a headless box. All image / movie outputs go to pytest's tmp_path - never into the repo.
#
#   Pixel-exactness is explicitly NOT a goal: the render tests assert STRUCTURE (camera vectors, non-blank output, file
#   produced, framing unchanged), never exact pixels.
#-----------------------------------------------------------------------------------------------------------------------

import math
import os

import numpy as np
import pytest

import pyvista as pv

from gaussian_isosurfaces.config     import AppConfig
from gaussian_isosurfaces.style      import swarm_style, resolve_style, cinematic_keyframes
from gaussian_isosurfaces.field      import SampleGrid, GaussianField
from gaussian_isosurfaces.isosurface import extract_isosurface
from gaussian_isosurfaces.renderer   import IsosurfaceRenderer, matlab_view_vectors


#-----------------------------------------------------------------------------------------------------------------------
# Independent expected-vector helper (NOT imported from renderer.py)
#
# This is the geometrically-correct MATLAB view(az, el) -> (direction, up) mapping, recomputed from
# the canonical trig formulas using the Python math library so the camera tests have a source of
# truth that is independent of the implementation under test. If the implementation diverges from
# this, the test - not this helper - is the oracle (adversarial integrity).
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: _expected_view_vectors
#
# Description:
#
#   Independently derive the expected (direction, up) unit vectors for a MATLAB view(az, el). Uses the canonical
#   formulas with az / el in radians:
#
#       p (target -> camera) = ( sin(az)*cos(el), -cos(az)*cos(el), sin(el) )
#       direction (cam->tgt) = -p
#       up                   = ( -sin(az)*sin(el), cos(az)*sin(el), cos(el) )
#
# Arguments:
#
#   azimuth_deg   : Azimuth in degrees (rotation about +z, counter-clockwise positive).
#   elevation_deg : Elevation in degrees above the xy-plane.
#
# Returns:
#
#   A ( direction, up ) tuple of two unit numpy float64 arrays of shape (3,).
#-----------------------------------------------------------------------------------------------------------------------

def _expected_view_vectors ( azimuth_deg, elevation_deg ):

    # Independently derive the expected (direction, up) unit vectors for a MATLAB view(az, el).

    azimuth   = math.radians ( azimuth_deg )
    elevation = math.radians ( elevation_deg )

    sin_azimuth   = math.sin ( azimuth )
    cos_azimuth   = math.cos ( azimuth )
    sin_elevation = math.sin ( elevation )
    cos_elevation = math.cos ( elevation )

    # p = target -> camera; the viewing direction (camera -> target) is its negation.

    target_to_camera = np.array (
        [
            sin_azimuth * cos_elevation,
            -cos_azimuth * cos_elevation,
            sin_elevation,
        ],
        dtype = np.float64,
    )

    direction = -target_to_camera

    up = np.array (
        [
            -sin_azimuth * sin_elevation,
            cos_azimuth * sin_elevation,
            cos_elevation,
        ],
        dtype = np.float64,
    )

    # Return the independently-derived pair to the caller.

    return direction, up


#-----------------------------------------------------------------------------------------------------------------------
# Real-mesh fixtures
#
# Build genuine metaball PolyData via the field + isosurface public APIs so the render tests exercise
# the renderer against real geometry, not a synthetic stand-in. These are PURE data builders - no
# Plotter, no GL - so they are safe to call even when rendering is unavailable.
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: _metaball_mesh
#
# Description:
#
#   Build a real metaball pyvista.PolyData at isovalue 0.5 from the given bump centres.
#
# Arguments:
#
#   centers     : Iterable of (x, y, z) bump centres.
#   half_extent : Cube half-extent for the sample grid (axes span [-half_extent, +half_extent]).
#   step        : Sample spacing.
#   variance    : Gaussian variance parameter v.
#
# Returns:
#
#   A non-empty pyvista.PolyData isosurface (the peak of each bump is 1.0, so the 0.5 contour exists).
#-----------------------------------------------------------------------------------------------------------------------

def _metaball_mesh ( centers, half_extent = 6.0, step = 0.5, variance = 1.0 ):

    # Build a real metaball pyvista.PolyData at isovalue 0.5 from the given bump centres.

    grid   = SampleGrid ( -half_extent, half_extent, step ).build ()
    field  = GaussianField ( grid )
    volume = field.sum_field ( centers, v = variance )

    return extract_isosurface ( volume, grid, 0.5 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: _small_mesh
#
# Description:
#
#   A single compact bump at the origin (small surface).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   A non-empty pyvista.PolyData isosurface for one bump at the origin.
#-----------------------------------------------------------------------------------------------------------------------

def _small_mesh ():

    # A single compact bump at the origin (small surface).

    return _metaball_mesh ( [ ( 0.0, 0.0, 0.0 ) ] )


#-----------------------------------------------------------------------------------------------------------------------
# Function: _large_mesh
#
# Description:
#
#   Several heavily-overlapping bumps near the origin (a large / merged blob).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   A non-empty pyvista.PolyData isosurface for several overlapping bumps near the origin.
#-----------------------------------------------------------------------------------------------------------------------

def _large_mesh ():

    # Several heavily-overlapping bumps near the origin (a large / merged blob).

    return _metaball_mesh (
        [
            ( 0.0, 0.0, 0.0 ),
            ( 1.2, 0.0, 0.0 ),
            ( -1.2, 0.0, 0.0 ),
            ( 0.0, 1.2, 0.0 ),
            ( 0.0, -1.2, 0.0 ),
        ]
    )


#-----------------------------------------------------------------------------------------------------------------------
# GL-availability gate
#
# Offscreen rendering works in this environment, so these tests SHOULD run and pass here. But on a
# GL-less CI box building a Plotter / screenshotting raises; this session-scoped probe detects that
# once and lets render-dependent tests skip cleanly instead of erroring. The camera-vector tests do
# NOT use this fixture - they are pure trig and must always run.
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
#   Session-scoped GL probe; skips the test when offscreen rendering is unavailable.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   True when offscreen rendering works. When it does not, the test is skipped with the probe's reason, so the GL-free
#   camera-vector tests still run on a headless box.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.fixture ( scope = "session" )
def gl_available ():

    # Session-scoped GL probe; skips the test when offscreen rendering is unavailable.

    ok, reason = _probe_offscreen_rendering ()

    if not ok:

        pytest.skip ( reason )

    return True


#-----------------------------------------------------------------------------------------------------------------------
# Function: offscreen_renderer
#
# Description:
#
#   A started offscreen IsosurfaceRenderer for the swarm scene, torn down after the test. The swarm config gives
#   orthographic projection (so the parallel-scale framing checks have a value to read) and offscreen = True so no
#   window opens. The renderer is started (Plotter + headlight + projection + ESC wiring established) and closed in
#   teardown.
#
# Arguments:
#
#   gl_available : The session-scoped GL probe fixture; gates this fixture on offscreen rendering being available.
#
# Returns:
#
#   Yields a started IsosurfaceRenderer.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def offscreen_renderer ( gl_available ):

    # Provide a started offscreen IsosurfaceRenderer for the swarm scene, torn down after the test.

    config   = AppConfig.for_scene ( "swarm" ).with_overrides ( offscreen = True, window_size = ( 200, 200 ) )
    renderer = IsosurfaceRenderer ( config )
    renderer.start ()

    try:

        yield renderer

    finally:

        renderer.close ()


#-----------------------------------------------------------------------------------------------------------------------
# Function: _screenshot_std
#
# Description:
#
#   Place mesh styled by style on a started renderer, render, and return the screenshot's std. A non-blank frame has
#   non-zero pixel variance; a blank (single-colour) frame has std 0. The camera is set from the style's view so the
#   actor is actually in frame.
#
# Arguments:
#
#   renderer : A started IsosurfaceRenderer.
#   mesh     : The metaball pyvista.PolyData to render.
#   style    : The style.StyleState to apply.
#
# Returns:
#
#   The float standard deviation of the screenshot pixel array.
#-----------------------------------------------------------------------------------------------------------------------

def _screenshot_std ( renderer, mesh, style ):

    # Place mesh styled by style on a started renderer, render, and return the screenshot's std.

    renderer.set_camera ( style.view )
    renderer.set_mesh ( mesh, style )
    renderer.set_axes ( style )
    renderer.render ()

    image = renderer.plotter.screenshot ( return_img = True )

    return float ( np.asarray ( image ).std () )

#====================================================================================================
# 1. CAMERA MAPPING - the crux (GL-free; runs unconditionally)
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_view_vectors_match_independent_derivation
#
# Description:
#
#   matlab_view_vectors reproduces the canonical view formulas, recomputed INDEPENDENTLY here. The expected
#   (direction, up) come from _expected_view_vectors (pure trig), not from the renderer. Tolerance 1e-6 is appropriate
#   for a double-precision trig identity. Both returned vectors must also be unit length (the mapping is
#   rotation-only by construction).
#
# Arguments:
#
#   azimuth_deg   : Parametrized azimuth in degrees.
#   elevation_deg : Parametrized elevation in degrees.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize (
    "azimuth_deg, elevation_deg",
    [
        ( 0.0, 0.0 ),
        ( 90.0, 0.0 ),
        ( 0.0, 90.0 ),
        ( 45.0, 22.5 ),
        ( 30.0, 10.0 ),
        ( 135.0, -15.0 ),
        ( -60.0, 40.0 ),
    ],
)
def test_view_vectors_match_independent_derivation ( azimuth_deg, elevation_deg ):

    # matlab_view_vectors reproduces the canonical view formulas, recomputed independently here.

    direction, up                   = matlab_view_vectors ( azimuth_deg, elevation_deg )
    expected_direction, expected_up = _expected_view_vectors ( azimuth_deg, elevation_deg )

    assert direction == pytest.approx ( expected_direction, abs = 1e-6 )
    assert up == pytest.approx ( expected_up, abs = 1e-6 )

    # Rotation-only mapping: both vectors are unit length.

    assert np.linalg.norm ( direction ) == pytest.approx ( 1.0, abs = 1e-9 )
    assert np.linalg.norm ( up ) == pytest.approx ( 1.0, abs = 1e-9 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_view_anchor_front
#
# Description:
#
#   Anchor view(0,0): direction == (0, +1, 0), up == (0, 0, 1) (the xz-plane front view). These literals are the known
#   stated anchors, asserted directly (not via the formula) so a sign error in the formula would still be caught here.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_view_anchor_front ():

    # Anchor view(0,0): direction == (0, +1, 0), up == (0, 0, 1) (the xz-plane front view).

    direction, up = matlab_view_vectors ( 0.0, 0.0 )

    assert direction == pytest.approx ( np.array ( [ 0.0, 1.0, 0.0 ] ), abs = 1e-6 )
    assert up == pytest.approx ( np.array ( [ 0.0, 0.0, 1.0 ] ), abs = 1e-6 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_view_anchor_azimuth_90
#
# Description:
#
#   Anchor view(90,0): the camera is on +x, so the viewing direction is (-1, 0, 0).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_view_anchor_azimuth_90 ():

    # Anchor view(90,0): the camera is on +x, so the viewing direction is (-1, 0, 0).

    direction, up = matlab_view_vectors ( 90.0, 0.0 )

    assert direction == pytest.approx ( np.array ( [ -1.0, 0.0, 0.0 ] ), abs = 1e-6 )

    # At zero elevation the up vector is still +z.

    assert up == pytest.approx ( np.array ( [ 0.0, 0.0, 1.0 ] ), abs = 1e-6 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_view_anchor_top_down
#
# Description:
#
#   Anchor view(0,90): looking straight down, the up vector swings to (0, 1, 0).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_view_anchor_top_down ():

    # Anchor view(0,90): looking straight down, the up vector swings to (0, 1, 0).

    direction, up = matlab_view_vectors ( 0.0, 90.0 )

    assert up == pytest.approx ( np.array ( [ 0.0, 1.0, 0.0 ] ), abs = 1e-6 )

    # Looking down -> viewing direction along -z.

    assert direction == pytest.approx ( np.array ( [ 0.0, 0.0, -1.0 ] ), abs = 1e-6 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_view_anchor_oblique
#
# Description:
#
#   Anchor view(45, 22.5): direction ~ (-0.6533, 0.6533, -0.3827), up ~ (-0.2706, 0.2706, 0.9239). These are the
#   cinematic / swarm oblique view (45, 45/2 == 22.5 exactly). The literals are hand-computed expected values; they are
#   also cross-checked against the independent formula (1e-6).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_view_anchor_oblique ():

    # Anchor view(45, 22.5): direction ~ (-0.6533, 0.6533, -0.3827), up ~ (-0.2706, 0.2706, 0.9239).

    direction, up = matlab_view_vectors ( 45.0, 22.5 )

    assert direction == pytest.approx ( np.array ( [ -0.6533, 0.6533, -0.3827 ] ), abs = 1e-4 )
    assert up == pytest.approx ( np.array ( [ -0.2706, 0.2706, 0.9239 ] ), abs = 1e-4 )

    # Cross-check against the independent formula at full tolerance.

    expected_direction, expected_up = _expected_view_vectors ( 45.0, 22.5 )
    assert direction == pytest.approx ( expected_direction, abs = 1e-6 )
    assert up == pytest.approx ( expected_up, abs = 1e-6 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_oblique_elevation_is_exactly_22_5
#
# Description:
#
#   The oblique literal is 45 / 2 == 22.5 exactly: view(45, 45/2) == view(45, 22.5). Guards against any rounding of the
#   elevation literal in the mapping path.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_oblique_elevation_is_exactly_22_5 ():

    # The oblique literal is 45 / 2 == 22.5 exactly: view(45, 45/2) == view(45, 22.5).

    direction_a, up_a = matlab_view_vectors ( 45.0, 45.0 / 2.0 )
    direction_b, up_b = matlab_view_vectors ( 45.0, 22.5 )

    assert direction_a == pytest.approx ( direction_b, abs = 1e-12 )
    assert up_a == pytest.approx ( up_b, abs = 1e-12 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_staticmethod_and_module_function_agree
#
# Description:
#
#   IsosurfaceRenderer.matlab_view_vectors and the module-level function are the same mapping. The renderer exposes the
#   pure helper both ways; both must yield identical vectors so callers / tests can reach either.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_staticmethod_and_module_function_agree ():

    # IsosurfaceRenderer.matlab_view_vectors and the module-level function are the same mapping.

    module_direction, module_up = matlab_view_vectors ( 33.0, 12.0 )
    static_direction, static_up = IsosurfaceRenderer.matlab_view_vectors ( 33.0, 12.0 )

    assert static_direction == pytest.approx ( module_direction, abs = 1e-12 )
    assert static_up == pytest.approx ( module_up, abs = 1e-12 )

#====================================================================================================
# 2. LIVE CAMERA - set_camera applies the mapping to the VTK camera (GL; skippable)
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_live_camera_front_view
#
# Description:
#
#   After set_camera((0,0)) the live VTK camera direction ~ (0,1,0) and up ~ (0,0,1). This proves set_camera actually
#   applies the MATLAB mapping to the camera, not just the helper. PyVista's camera.direction is the viewing direction
#   (camera -> focal) == the mapping's view_direction. Tolerance 1e-5 covers VTK's float round-trip through the camera.
#
# Arguments:
#
#   offscreen_renderer : A started offscreen IsosurfaceRenderer fixture.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_live_camera_front_view ( offscreen_renderer ):

    # After set_camera((0,0)) the live VTK camera direction ~ (0,1,0) and up ~ (0,0,1).

    offscreen_renderer.set_camera ( ( 0.0, 0.0 ) )

    camera = offscreen_renderer.plotter.camera

    assert np.asarray ( camera.direction ) == pytest.approx ( np.array ( [ 0.0, 1.0, 0.0 ] ), abs = 1e-5 )
    assert np.asarray ( camera.up ) == pytest.approx ( np.array ( [ 0.0, 0.0, 1.0 ] ), abs = 1e-5 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_live_camera_oblique_matches_mapping
#
# Description:
#
#   After set_camera((45,22.5)) the live camera direction / up match the INDEPENDENT mapping. Expected vectors come
#   from _expected_view_vectors (pure trig), so this asserts the VTK camera reproduces the geometrically-correct
#   oblique view, not whatever the renderer might compute internally. Tolerance 1e-5 for the VTK float round-trip.
#
# Arguments:
#
#   offscreen_renderer : A started offscreen IsosurfaceRenderer fixture.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_live_camera_oblique_matches_mapping ( offscreen_renderer ):

    # After set_camera((45,22.5)) the live camera direction / up match the independent mapping.

    offscreen_renderer.set_camera ( ( 45.0, 22.5 ) )

    expected_direction, expected_up = _expected_view_vectors ( 45.0, 22.5 )
    camera                          = offscreen_renderer.plotter.camera

    assert np.asarray ( camera.direction ) == pytest.approx ( expected_direction, abs = 1e-5 )
    assert np.asarray ( camera.up ) == pytest.approx ( expected_up, abs = 1e-5 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_live_camera_focal_point_at_origin
#
# Description:
#
#   The focal point stays at the origin - the grids are symmetric cubes centred there. A non-origin focal point would
#   mean the camera is not aimed at the metaball cube's centre.
#
# Arguments:
#
#   offscreen_renderer : A started offscreen IsosurfaceRenderer fixture.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_live_camera_focal_point_at_origin ( offscreen_renderer ):

    # The focal point stays at the origin - the grids are symmetric cubes centred there.

    offscreen_renderer.set_camera ( ( 45.0, 22.5 ) )

    camera = offscreen_renderer.plotter.camera

    assert np.asarray ( camera.focal_point ) == pytest.approx ( np.array ( [ 0.0, 0.0, 0.0 ] ), abs = 1e-6 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_set_camera_is_a_noop_when_the_scheduled_view_is_unchanged
#
# Description:
#
#   Calling set_camera again with the SAME view must NOT reset the camera, so an interactive orbit between identical
#   scheduled frames survives. Regression: the scene loop calls set_camera every frame; re-applying it every frame made
#   the live window snap back to the scheduled angle and fight the mouse. The procedure:
#
#   - The first call applies the view.
#   - A user orbit then moves the camera.
#   - A second call with the same view is a no-op (position preserved).
#   - A call with a DIFFERENT view applies (direction changes to the new mapping).
#
# Arguments:
#
#   offscreen_renderer : A started offscreen IsosurfaceRenderer fixture.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_set_camera_is_a_noop_when_the_scheduled_view_is_unchanged ( offscreen_renderer ):

    # Calling set_camera again with the same view must not reset the camera, so an interactive orbit survives.

    renderer = offscreen_renderer

    renderer.set_camera ( ( 0.0, 0.0 ) )

    # Simulate an interactive orbit / zoom: move the camera off the scheduled pose.

    renderer.plotter.camera.position = ( 5.0, -5.0, 5.0 )
    moved_position                   = tuple ( float ( v ) for v in renderer.plotter.camera.position )

    # Same scheduled view -> no-op -> the user's camera move is preserved.

    renderer.set_camera ( ( 0.0, 0.0 ) )
    assert tuple ( float ( v ) for v in renderer.plotter.camera.position ) == pytest.approx ( moved_position )

    # A different scheduled view DOES apply (snaps to the new band's view).

    renderer.set_camera ( ( 45.0, 22.5 ) )
    expected_direction, _expected_up = _expected_view_vectors ( 45.0, 22.5 )
    assert np.asarray ( renderer.plotter.camera.direction ) == pytest.approx ( expected_direction, abs = 1e-5 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_set_axes_skips_rebuild_when_visibility_unchanged
#
# Description:
#
#   set_axes rebuilds the grid / bounds actor only when the axis|grid visibility CHANGES, not every frame. Regression:
#   the scene loop calls set_axes every frame; removing + re-adding the bounds actor every frame made the grid flicker.
#   A repeat call with the same visibility must touch nothing; a change must rebuild.
#
# Arguments:
#
#   offscreen_renderer : A started offscreen IsosurfaceRenderer fixture.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_set_axes_skips_rebuild_when_visibility_unchanged ( offscreen_renderer ):

    # set_axes rebuilds the grid / bounds actor only when the axis|grid visibility changes, not every frame.

    import dataclasses
    from unittest import mock

    renderer = offscreen_renderer

    # First application (axis + grid on) builds the bounds actor.

    renderer.set_axes ( swarm_style () )

    # A second call with the SAME visibility must not touch the bounds actor at all.

    with mock.patch.object (
        renderer.plotter,
        "remove_bounds_axes",
        wraps = renderer.plotter.remove_bounds_axes
    ) as remove_spy:

        with mock.patch.object ( renderer.plotter, "show_grid", wraps = renderer.plotter.show_grid ) as show_spy:

            renderer.set_axes ( swarm_style () )

            assert remove_spy.call_count == 0
            assert show_spy.call_count == 0

    # Changing the visibility (axis + grid OFF) DOES rebuild (here, removes the actor).

    axes_off = dataclasses.replace ( swarm_style (), axis = False, grid = False )

    with mock.patch.object (
        renderer.plotter,
        "remove_bounds_axes",
        wraps = renderer.plotter.remove_bounds_axes
    ) as remove_spy:

        renderer.set_axes ( axes_off )

        assert remove_spy.call_count == 1

#====================================================================================================
# 3. OFFSCREEN RENDER -> NON-BLANK output + streamed MP4 (GL; skippable)
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_offscreen_render_non_blank
#
# Description:
#
#   A real metaball mesh rendered offscreen produces a NON-BLANK screenshot (pixel std > 0). A blank (single-colour)
#   frame has std exactly 0; a frame containing a lit / coloured surface against the black background has positive
#   variance. This is the structural "something was drawn" check - structure, not pixels.
#
# Arguments:
#
#   offscreen_renderer : A started offscreen IsosurfaceRenderer fixture.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_offscreen_render_non_blank ( offscreen_renderer ):

    # A real metaball mesh rendered offscreen produces a non-blank screenshot (pixel std > 0).

    mesh  = _small_mesh ()
    style = swarm_style ( wireframe = False )

    pixel_std = _screenshot_std ( offscreen_renderer, mesh, style )

    assert pixel_std > 0.0


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_streamed_mp4_written
#
# Description:
#
#   open_movie + write_frame per frame streams a non-trivial MP4 to disk. Opens the movie BEFORE the first frame (the
#   required order), writes a few frames of a real metaball, closes, and asserts the file exists and is non-trivial
#   (> 1 KB - a real H.264 stream, not an empty container). The output goes to tmp_path, never the repo.
#
# Arguments:
#
#   gl_available : The session-scoped GL probe fixture; gates this test on offscreen rendering being available.
#   tmp_path     : pytest temporary directory for the MP4 output.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_streamed_mp4_written ( gl_available, tmp_path ):

    # open_movie + write_frame per frame streams a non-trivial MP4 to disk.

    config   = AppConfig.for_scene ( "swarm" ).with_overrides ( offscreen = True, window_size = ( 200, 200 ), fps = 12 )
    renderer = IsosurfaceRenderer ( config )
    renderer.start ()

    movie_path = tmp_path / "render_smoke.mp4"

    try:

        mesh  = _small_mesh ()
        style = swarm_style ( wireframe = False )

        renderer.set_camera ( style.view )
        renderer.open_movie ( str ( movie_path ) )

        # Stream several frames (re-placing the SAME-named actor each frame, no accumulation).

        for _frame in range ( 5 ):

            renderer.set_mesh ( mesh, style )
            renderer.write_frame ()

    finally:

        renderer.close ()

    assert movie_path.exists ()
    assert os.path.getsize ( movie_path ) > 1024

#====================================================================================================
# 4. WIREFRAME vs SOLID - both render non-blank, and differ (GL; skippable)
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_wireframe_and_solid_both_non_blank
#
# Description:
#
#   Both a wireframe and a solid StyleState render to a NON-BLANK image, and the two frames differ. Uses
#   swarm_style(wireframe=True) (white edges, no face) and swarm_style(wireframe=False) (solid blue Phong). Both must
#   draw something (std > 0); and because a white wireframe and a solid blue surface are visually distinct, their pixel
#   statistics must not be identical.
#
# Arguments:
#
#   offscreen_renderer : A started offscreen IsosurfaceRenderer fixture.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_wireframe_and_solid_both_non_blank ( offscreen_renderer ):

    # Both a wireframe and a solid StyleState render to a non-blank image, and the two frames differ.

    mesh = _large_mesh ()

    solid_std     = _screenshot_std ( offscreen_renderer, mesh, swarm_style ( wireframe = False ) )
    wireframe_std = _screenshot_std ( offscreen_renderer, mesh, swarm_style ( wireframe = True ) )

    assert solid_std > 0.0
    assert wireframe_std > 0.0

    # The two styles are visually distinct, so the frame statistics must differ.

    assert solid_std != pytest.approx ( wireframe_std, abs = 1e-9 )

#====================================================================================================
# 5. LIGHTING on / off - both render non-blank; actor lighting follows the style (GL; skippable)
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_lit_and_unlit_both_render
#
# Description:
#
#   A lit (lighting=True) and an unlit (lighting=False) solid style both render NON-BLANK. The swarm solid style is lit;
#   the wireframe style is unlit. Both must produce a non-blank frame: disabling lighting on the actor must NOT remove
#   the surface, only its shading - the headlight stays, the actor's lighting flag toggles.
#
# Arguments:
#
#   offscreen_renderer : A started offscreen IsosurfaceRenderer fixture.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_lit_and_unlit_both_render ( offscreen_renderer ):

    # A lit (lighting=True) and an unlit (lighting=False) solid style both render non-blank.

    mesh = _large_mesh ()

    lit_std   = _screenshot_std ( offscreen_renderer, mesh, swarm_style ( wireframe = False ) )   # lighting = True.
    unlit_std = _screenshot_std ( offscreen_renderer, mesh, swarm_style ( wireframe = True ) )    # lighting = False.

    assert lit_std > 0.0
    assert unlit_std > 0.0


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_actor_lighting_flag_follows_style
#
# Description:
#
#   The metaball actor's lighting property follows StyleState.lighting. A lit solid style must leave the actor lit; an
#   unlit style must disable lighting on the ACTOR (not by removing the light). We read the actor's VTK property
#   lighting flag; if the property is not exposed in this PyVista build, the assertion that both styles still RENDER
#   (above) is the fallback.
#
# Arguments:
#
#   offscreen_renderer : A started offscreen IsosurfaceRenderer fixture.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_actor_lighting_flag_follows_style ( offscreen_renderer ):

    # The metaball actor's lighting property follows StyleState.lighting.

    mesh = _large_mesh ()

    # Lit solid style.

    lit_style = swarm_style ( wireframe = False )
    offscreen_renderer.set_camera ( lit_style.view )
    lit_actor = offscreen_renderer.set_mesh ( mesh, lit_style )

    lit_property = getattr ( lit_actor, "prop", None )

    if lit_property is None or not hasattr ( lit_property, "lighting" ):

        pytest.skip ( "actor lighting property not exposed in this PyVista build; render-only fallback applies." )

    assert bool ( lit_property.lighting ) is True

    # Unlit style on the SAME renderer (replaces the actor under the constant name).

    unlit_style = swarm_style ( wireframe = True )
    unlit_actor = offscreen_renderer.set_mesh ( mesh, unlit_style )

    assert bool ( unlit_actor.prop.lighting ) is False

#====================================================================================================
# 6. FIXED BOUNDS / NO AUTO-ZOOM - framing constant across actor sizes (GL; skippable)
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_fixed_bounds_no_auto_zoom
#
# Description:
#
#   Framing does NOT change when the actor changes size: camera position and parallel scale are UNCHANGED between a
#   small bump and a large merged blob (bounds locked to the cube). Procedure: set the camera once, then set_mesh a
#   small mesh and a clearly larger mesh, reading the camera position and (orthographic -> ) parallel_scale after
#   each. Because framing is locked to the fixed grid cube, both must match within a tight tolerance - proving the
#   view never auto-zooms to the actor as the metaballs grow / shrink frame to frame.
#
# Arguments:
#
#   offscreen_renderer : A started offscreen IsosurfaceRenderer fixture.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_fixed_bounds_no_auto_zoom ( offscreen_renderer ):

    # Framing does not change when the actor changes size: camera position and parallel scale stay locked to the cube.

    small_mesh = _small_mesh ()
    large_mesh = _large_mesh ()

    # Sanity: the two meshes really are different sizes (so a no-auto-zoom result is meaningful).

    small_diagonal = float ( np.linalg.norm ( np.ptp ( np.asarray ( small_mesh.points ), axis = 0 ) ) )
    large_diagonal = float ( np.linalg.norm ( np.ptp ( np.asarray ( large_mesh.points ), axis = 0 ) ) )
    assert large_diagonal > small_diagonal * 1.2

    style  = swarm_style ( wireframe = False )      # orthographic projection -> parallel_scale is meaningful.
    camera = offscreen_renderer.plotter.camera

    offscreen_renderer.set_camera ( style.view )

    # Frame the small mesh.

    offscreen_renderer.set_mesh ( small_mesh, style )
    offscreen_renderer.render ()
    small_position       = np.asarray ( camera.position, dtype = np.float64 ).copy ()
    small_parallel_scale = float ( camera.parallel_scale )

    # Frame the large mesh (same camera; bounds stay locked to the fixed cube).

    offscreen_renderer.set_mesh ( large_mesh, style )
    offscreen_renderer.render ()
    large_position       = np.asarray ( camera.position, dtype = np.float64 ).copy ()
    large_parallel_scale = float ( camera.parallel_scale )

    # Position and parallel scale are unchanged -> no auto-zoom to the actor.

    assert large_position == pytest.approx ( small_position, abs = 1e-6 )
    assert large_parallel_scale == pytest.approx ( small_parallel_scale, abs = 1e-6 )

#====================================================================================================
# 7. requested_stop / ESC wiring (mostly GL-free)
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_requested_stop_false_after_start
#
# Description:
#
#   requested_stop is False immediately after start - nothing has asked to stop.
#
# Arguments:
#
#   offscreen_renderer : A started offscreen IsosurfaceRenderer fixture.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_requested_stop_false_after_start ( offscreen_renderer ):

    # requested_stop is False immediately after start - nothing has asked to stop.

    assert offscreen_renderer.requested_stop is False


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_on_key_sets_requested_stop
#
# Description:
#
#   Invoking the wired ESC callback (on_key) sets requested_stop True. Offscreen plotters deliver no key events, so we
#   call on_key directly - the same callable wired to the 'Escape' key event in start - and confirm the flag flips.
#
# Arguments:
#
#   offscreen_renderer : A started offscreen IsosurfaceRenderer fixture.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_on_key_sets_requested_stop ( offscreen_renderer ):

    # Invoking the wired ESC callback (on_key) sets requested_stop True.

    assert offscreen_renderer.requested_stop is False

    offscreen_renderer.on_key ()

    assert offscreen_renderer.requested_stop is True


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_requested_stop_without_gl
#
# Description:
#
#   The stop flag works WITHOUT any Plotter / GL: a fresh renderer reports False, and the ESC callback flips it to True
#   even before start. This guards the stop contract on a fully headless box - it never touches a Plotter, so it must
#   pass regardless of GL availability (it is intentionally NOT gated on gl_available).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_requested_stop_without_gl ():

    # The stop flag works without any Plotter / GL: a fresh renderer reports False, and the ESC callback flips it True.

    config   = AppConfig.for_scene ( "swarm" ).with_overrides ( offscreen = True )
    renderer = IsosurfaceRenderer ( config )

    assert renderer.requested_stop is False

    renderer.on_key ()

    assert renderer.requested_stop is True

#====================================================================================================
# Lifecycle guards - Plotter-dependent methods fail loudly before start (GL-free)
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_methods_require_start
#
# Description:
#
#   Plotter-dependent methods raise RuntimeError when called before start. Constructing a renderer is side-effect-free
#   (no Plotter until start), so any frame method must fail loudly rather than dereference a None Plotter. This is
#   GL-free - no Plotter is ever created.
#
# Arguments:
#
#   operation : Parametrized callable that invokes one Plotter-dependent method on a renderer.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize (
    "operation",
    [
        lambda r : r.set_camera ( ( 0.0, 0.0 ) ),
        lambda r : r.set_mesh ( pv.Sphere (), swarm_style () ),
        lambda r : r.set_axes ( swarm_style () ),
        lambda r : r.open_movie ( "unused.mp4" ),
        lambda r : r.write_frame (),
        lambda r : r.render (),
    ],
)
def test_methods_require_start ( operation ):

    # Plotter-dependent methods raise RuntimeError when called before start.

    config   = AppConfig.for_scene ( "swarm" ).with_overrides ( offscreen = True )
    renderer = IsosurfaceRenderer ( config )

    with pytest.raises ( RuntimeError ):

        operation ( renderer )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_close_is_idempotent
#
# Description:
#
#   close is safe to call before start and more than once. A never-started renderer has no Plotter; close must be a
#   no-op, and a second close must not raise. This is GL-free.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_close_is_idempotent ():

    # close is safe to call before start and more than once.

    config   = AppConfig.for_scene ( "swarm" ).with_overrides ( offscreen = True )
    renderer = IsosurfaceRenderer ( config )

    renderer.close ()
    renderer.close ()

    assert renderer.requested_stop is False

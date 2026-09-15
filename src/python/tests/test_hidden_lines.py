#-----------------------------------------------------------------------------------------------------------------------
# Module:  test_hidden_lines.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Independent acceptance suite for the --hidden-lines HLR toggle (the Python port of the MATLAB hidden on/off). It is
#   written as an independent verifier: it exercises ONLY the public surface (build_parser / build_config, AppConfig,
#   IsosurfaceRenderer) and encodes every expectation as a fixed literal, never by copying values out of cli.py /
#   renderer.py internals - so a regression in those internals shows up as a failing assertion here.
#
#   - DEFAULT (test group 1): AppConfig.for_scene(...).hidden_line_removal must be False for BOTH scenes, keeping the
#     see-through wireframe look unless the user opts in. The literal False is the independent oracle - the suite fixes
#     the expected default rather than reading DEFAULT_HIDDEN_LINE_REMOVAL from the module.
#   - CLI MAPPING (test group 2), via the BooleanOptionalAction flag:
#       - --hidden-lines     -> the config field is True.
#       - --no-hidden-lines  -> the config field is False.
#       - flag UNSET         -> the per-scene default (False) survives the merge.
#     The merged config is produced by the real build_config ( build_parser ().parse_args ( argv ) ) - public API only.
#   - NO-CLOBBER (test group 3): with only --scene set, the resolved config must equal AppConfig.for_scene ( scene )
#     EXACTLY. The comparison target is read from AppConfig.for_scene itself, so adding the new field must not break the
#     whole-object equality - an unset BooleanOptionalAction defaulting to None is dropped by the merge, exactly like
#     the other toggles. This catches the store_true / False-clobber class of bug for the new flag.
#   - RENDERER APPLICATION (test group 4, GL, SKIPPABLE): a STARTED renderer must reflect the config's HLR choice on its
#     VTK renderer - plotter.renderer.GetUseHiddenLineRemoval() is 1 when hidden_line_removal = True and 0 when False.
#     The config is built via the public AppConfig.for_scene('swarm').with_overrides(...) path.
#   - END-TO-END (test group 5, GL, SKIPPABLE, optional): HLR mainly affects WIREFRAME rendering - ON hides wireframe
#     edges occluded by the surface, so a real wireframe metaball rendered offscreen produces FEWER lit edge pixels with
#     HLR on than off. Both frames must be non-blank; the two edge-pixel counts must DIFFER (HLR on < off).
#
#   GL robustness:
#
#   - The DEFAULT / CLI / NO-CLOBBER tests are GL-free and run UNCONDITIONALLY (they are the crux of the toggle's
#     wiring).
#   - The renderer / end-to-end tests depend on a session-scoped gl_available probe (a tiny offscreen Plotter + sphere
#     screenshot) and pytest.skip - rather than fail - on a GL-less box.
#   - Meshes are kept small (step 0.5) and windows tiny; nothing is written to the repo.
#-----------------------------------------------------------------------------------------------------------------------

import numpy as np
import pytest

import pyvista as pv

from gaussian_isosurfaces.config     import AppConfig
from gaussian_isosurfaces.style      import swarm_style
from gaussian_isosurfaces.field      import SampleGrid, GaussianField
from gaussian_isosurfaces.isosurface import extract_isosurface
from gaussian_isosurfaces.renderer   import IsosurfaceRenderer
from gaussian_isosurfaces.cli        import build_parser, build_config

# Independently encoded ground truth - the expected default for the HLR toggle.
# Encoded here as a literal, NOT imported from config.DEFAULT_HIDDEN_LINE_REMOVAL, so this suite is an independent
# oracle for "default is OFF (preserve the see-through wireframe look)".

EXPECTED_DEFAULT_HIDDEN_LINE_REMOVAL = False


#-----------------------------------------------------------------------------------------------------------------------
# Function: _probe_offscreen_rendering
#
# Description:
#
#   Try to create a tiny offscreen Plotter and screenshot a sphere. This is the GL-availability gate: the default / CLI
#   / no-clobber tests are pure and run unconditionally, while the renderer / end-to-end tests need a usable GL context;
#   this session-scoped probe detects its absence once and lets those tests skip cleanly on a headless box instead of
#   erroring. (Mirrors the probe in test_renderer.py / test_cli.py - intentionally duplicated so this file stays a
#   self-contained independent suite.)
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
#   default / CLI / no-clobber tests still run on a headless box.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.fixture ( scope = "session" )
def gl_available ():

    # Session-scoped GL probe; skips the test when offscreen rendering is unavailable.

    ok, reason = _probe_offscreen_rendering ()

    if not ok:

        pytest.skip ( reason )

    return True


#-----------------------------------------------------------------------------------------------------------------------
# Function: _config_from_argv
#
# Description:
#
#   Parse argv with the real parser and merge it into an AppConfig. This is the local merge helper - it parses an argv
#   and resolves it the way the CLI does, using ONLY the public build_parser / build_config; it never reaches into
#   cli.py internals.
#
# Arguments:
#
#   argv : The argument vector (list of strings) as it would arrive on the command line.
#
# Returns:
#
#   The resolved AppConfig produced by build_config ( parse_args ( argv ) ).
#-----------------------------------------------------------------------------------------------------------------------

def _config_from_argv ( argv ):

    # Parse argv with the real parser and merge it into an AppConfig (public API only).

    parser = build_parser ()
    args   = parser.parse_args ( argv )

    # Return the merged configuration to the caller.

    return build_config ( args )


#-----------------------------------------------------------------------------------------------------------------------
# Function: _metaball_mesh
#
# Description:
#
#   Build a real metaball pyvista.PolyData at isovalue 0.5 from the given bump centres. This is the real-mesh builder
#   (PURE - no Plotter, no GL) for the end-to-end wireframe test: it builds a genuine merged metaball PolyData via the
#   field + isosurface public APIs, so the HLR effect is tested against real geometry with occluded back edges, not a
#   synthetic stand-in.
#
# Arguments:
#
#   centers     : Iterable of (x, y, z) bump centres.
#   half_extent : Cube half-extent for the sample grid (axes span [-half_extent, +half_extent]).
#   step        : Sample spacing (kept at 0.5 so the mesh stays small / fast).
#   variance    : Gaussian variance parameter v.
#
# Returns:
#
#   A non-empty pyvista.PolyData isosurface (each bump peaks at 1.0, so the 0.5 contour exists).
#-----------------------------------------------------------------------------------------------------------------------

def _metaball_mesh ( centers, half_extent = 6.0, step = 0.5, variance = 1.0 ):

    # Build a real metaball pyvista.PolyData at isovalue 0.5 from the given bump centres.

    grid   = SampleGrid ( -half_extent, half_extent, step ).build ()
    field  = GaussianField ( grid )
    volume = field.sum_field ( centers, v = variance )

    return extract_isosurface ( volume, grid, 0.5 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: _merged_blob_mesh
#
# Description:
#
#   Several heavily-overlapping bumps near the origin -> a closed blob with occluded back edges.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   A non-empty pyvista.PolyData isosurface for the merged blob.
#-----------------------------------------------------------------------------------------------------------------------

def _merged_blob_mesh ():

    # Several heavily-overlapping bumps near the origin -> a closed blob with occluded back edges.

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
# Function: _white_edge_pixel_count
#
# Description:
#
#   Count near-white (lit wireframe edge) pixels in an RGB screenshot. The swarm wireframe style draws WHITE edges on a
#   BLACK background, so a near-white pixel is an edge pixel. With HLR ON the occluded back edges are removed, so this
#   count must DROP.
#
# Arguments:
#
#   image : An (H, W, 3) uint8 RGB screenshot array.
#
# Returns:
#
#   The integer number of near-white pixels (all three channels >= 200).
#-----------------------------------------------------------------------------------------------------------------------

def _white_edge_pixel_count ( image ):

    # Count near-white (lit wireframe edge) pixels in an RGB screenshot.

    pixels = np.asarray ( image )

    # A near-white pixel: every RGB channel is bright. The black background is ~0, so this isolates the
    # white wireframe edges.

    near_white = np.all ( pixels [ ..., : 3 ] >= 200, axis = -1 )

    return int ( np.count_nonzero ( near_white ) )

#====================================================================================================
# Test group 1 - CONFIG DEFAULT: HLR is OFF for BOTH scenes (default = off keeps the wireframe see-through).
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestConfigDefault
#
# Description:
#
#   The HLR default is OFF for both scenes (preserves the see-through wireframe look).
#-----------------------------------------------------------------------------------------------------------------------

class TestConfigDefault:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_cinematic_default_is_off
    #
    # Description:
    #
    #   Default is OFF; the cinematic scene must inherit the dataclass default of False.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_cinematic_default_is_off ( self ):

        # Default is OFF; the cinematic scene must inherit the dataclass default of False.

        assert AppConfig.for_scene ( "cinematic" ).hidden_line_removal is EXPECTED_DEFAULT_HIDDEN_LINE_REMOVAL

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_swarm_default_is_off
    #
    # Description:
    #
    #   Default is OFF; the swarm scene must inherit the dataclass default of False.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_swarm_default_is_off ( self ):

        # Default is OFF; the swarm scene must inherit the dataclass default of False.

        assert AppConfig.for_scene ( "swarm" ).hidden_line_removal is EXPECTED_DEFAULT_HIDDEN_LINE_REMOVAL

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_field_is_a_real_bool
    #
    # Description:
    #
    #   The field is a boolean toggle, not a truthy stand-in - both scenes expose an actual bool.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_field_is_a_real_bool ( self ):

        # The field is a boolean toggle, not a truthy stand-in - both scenes expose an actual bool.

        assert isinstance ( AppConfig.for_scene ( "cinematic" ).hidden_line_removal, bool )
        assert isinstance ( AppConfig.for_scene ( "swarm" ).hidden_line_removal, bool )

#====================================================================================================
# Test group 2 - CLI MAPPING: --hidden-lines / --no-hidden-lines / unset map onto the config field.
#
# BooleanOptionalAction yields --hidden-lines (True) and --no-hidden-lines (False); unset -> the
# per-scene default (False) survives the merge. Every expectation is a fixed literal, not a value
# copied from cli.py.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestCliMapping
#
# Description:
#
#   --hidden-lines -> True, --no-hidden-lines -> False, unset -> default False (via build_config).
#-----------------------------------------------------------------------------------------------------------------------

class TestCliMapping:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_unset_keeps_default_false
    #
    # Description:
    #
    #   Flag omitted: BooleanOptionalAction default = None is dropped by the merge, so the per-scene default (False)
    #   stands. This proves the unset flag did NOT clobber the scene default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_unset_keeps_default_false ( self ):

        # Flag omitted: BooleanOptionalAction default = None is dropped by the merge, so the per-scene
        # default (False) stands. This proves the unset flag did NOT clobber the scene default.

        config = _config_from_argv ( [ "--scene", "swarm" ] )
        assert config.hidden_line_removal is False

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_hidden_lines_sets_true
    #
    # Description:
    #
    #   --hidden-lines (the True form of the BooleanOptionalAction) -> field True.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_hidden_lines_sets_true ( self ):

        # --hidden-lines (the True form of the BooleanOptionalAction) -> field True.

        config = _config_from_argv ( [ "--scene", "swarm", "--hidden-lines" ] )
        assert config.hidden_line_removal is True

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_no_hidden_lines_sets_false
    #
    # Description:
    #
    #   --no-hidden-lines (the False form) -> field False (explicitly forced off, == the default).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_no_hidden_lines_sets_false ( self ):

        # --no-hidden-lines (the False form) -> field False (explicitly forced off, == the default).

        config = _config_from_argv ( [ "--scene", "swarm", "--no-hidden-lines" ] )
        assert config.hidden_line_removal is False

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_parser_exposes_hidden_lines_dest
    #
    # Description:
    #
    #   The flag's dest is hidden_lines; --hidden-lines -> True, --no-hidden-lines -> False, unset -> None on the
    #   namespace (BooleanOptionalAction, default None). This pins the parser's raw tri-state BEFORE the merge collapses
    #   None to the scene default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_parser_exposes_hidden_lines_dest ( self ):

        # The flag's dest is `hidden_lines`; --hidden-lines -> True, --no-hidden-lines -> False, unset
        # -> None on the namespace (BooleanOptionalAction, default None). This pins the parser's raw
        # tri-state BEFORE the merge collapses None to the scene default.

        parser = build_parser ()

        assert parser.parse_args ( [ "--scene", "swarm" ] ).hidden_lines is None
        assert parser.parse_args ( [ "--scene", "swarm", "--hidden-lines" ] ).hidden_lines is True
        assert parser.parse_args ( [ "--scene", "swarm", "--no-hidden-lines" ] ).hidden_lines is False

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_cinematic_hidden_lines_sets_true
    #
    # Description:
    #
    #   The flag works on the cinematic scene too (it is a shared rendering field, not swarm-only).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_cinematic_hidden_lines_sets_true ( self ):

        # The flag works on the cinematic scene too (it is a shared rendering field, not swarm-only).

        config = _config_from_argv ( [ "--scene", "cinematic", "--hidden-lines" ] )
        assert config.hidden_line_removal is True

#====================================================================================================
# Test group 3 - NO-CLOBBER: with only --scene, build_config reproduces the scene default EXACTLY.
#
# The crux: adding the new field must not break the whole-object clobber-safe merge. The comparison
# target is AppConfig.for_scene(...) - the authoritative source of truth - so this stays in lockstep
# with that default, and an unset BooleanOptionalAction (None) must be dropped just like the other toggles.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestNoClobber
#
# Description:
#
#   With only --scene, the new HLR field does not break the exact per-scene-default reproduction.
#-----------------------------------------------------------------------------------------------------------------------

class TestNoClobber:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_swarm_whole_config_unchanged
    #
    # Description:
    #
    #   Whole-object equality for the swarm scene: every field, including the new hidden_line_removal, matches the
    #   authoritative swarm default. A None-defaulted flag clobbering the field would break this.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_swarm_whole_config_unchanged ( self ):

        # Whole-object equality for the swarm scene reproduces the authoritative per-scene default.

        expected = AppConfig.for_scene ( "swarm" )
        config   = _config_from_argv ( [ "--scene", "swarm" ] )

        # Whole-object equality: every field, including the new hidden_line_removal, matches the
        # authoritative swarm default. A None-defaulted flag clobbering the field would break this.

        assert config == expected
        assert config.hidden_line_removal == expected.hidden_line_removal

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_cinematic_whole_config_unchanged
    #
    # Description:
    #
    #   Whole-object equality for the cinematic scene: the resolved config matches the authoritative cinematic default,
    #   including the new hidden_line_removal field.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_cinematic_whole_config_unchanged ( self ):

        # Whole-object equality for the cinematic scene reproduces the authoritative per-scene default.

        expected = AppConfig.for_scene ( "cinematic" )
        config   = _config_from_argv ( [ "--scene", "cinematic" ] )

        assert config == expected
        assert config.hidden_line_removal == expected.hidden_line_removal

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_unrelated_override_leaves_hlr_at_default
    #
    # Description:
    #
    #   Overriding an UNRELATED flag (frames) must not disturb the HLR field - it stays at the scene default (the
    #   no-clobber crux applied to the new field specifically).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_unrelated_override_leaves_hlr_at_default ( self ):

        # Overriding an UNRELATED flag (frames) must not disturb the HLR field - it stays at the scene
        # default (the no-clobber crux applied to the new field specifically).

        config = _config_from_argv ( [ "--scene", "swarm", "--frames", "7" ] )

        assert config.frames == 7
        assert config.hidden_line_removal is False

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_hidden_lines_override_leaves_rest_at_default
    #
    # Description:
    #
    #   Conversely, setting ONLY --hidden-lines must flip the HLR field and leave every other field at the swarm default
    #   - the override is surgical.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_hidden_lines_override_leaves_rest_at_default ( self ):

        # Conversely, setting ONLY --hidden-lines must flip the HLR field and leave every other field at
        # the swarm default - the override is surgical.

        expected = AppConfig.for_scene ( "swarm" )
        config   = _config_from_argv ( [ "--scene", "swarm", "--hidden-lines" ] )

        assert config.hidden_line_removal is True
        assert config.frames == expected.frames
        assert config.fps == expected.fps
        assert config.resolution_step == expected.resolution_step
        assert config.wireframe == expected.wireframe
        assert config.oblique == expected.oblique
        assert config.offscreen == expected.offscreen
        assert config.window_size == expected.window_size
        assert config.projection == expected.projection

#====================================================================================================
# Test group 4 - RENDERER APPLICATION (GL, SKIPPABLE): start() applies HLR to the VTK renderer.
#
# A started renderer must reflect config.hidden_line_removal on its VTK renderer:
# GetUseHiddenLineRemoval() == 1 when ON, 0 when OFF. The config is built via the public
# AppConfig.for_scene('swarm').with_overrides(...) path; the renderer is always closed afterwards.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestRendererApplication
#
# Description:
#
#   A started IsosurfaceRenderer applies config.hidden_line_removal to its VTK renderer.
#-----------------------------------------------------------------------------------------------------------------------

class TestRendererApplication:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: _started_renderer
    #
    # Description:
    #
    #   Build + start an offscreen swarm renderer with the given HLR setting.
    #
    # Arguments:
    #
    #   hidden_line_removal : The HLR flag to put on the config.
    #
    # Returns:
    #
    #   A started IsosurfaceRenderer (caller MUST close it).
    #-------------------------------------------------------------------------------------------------------------------

    def _started_renderer ( self, hidden_line_removal ):

        # Build + start an offscreen swarm renderer with the given HLR setting.

        config = AppConfig.for_scene ( "swarm" ).with_overrides (
            offscreen           = True,
            window_size         = ( 200, 200 ),
            hidden_line_removal = hidden_line_removal,
        )

        renderer = IsosurfaceRenderer ( config )
        renderer.start ()

        return renderer

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_hlr_on_sets_use_flag
    #
    # Description:
    #
    #   With hidden_line_removal = True, the VTK renderer reports GetUseHiddenLineRemoval() == 1.
    #
    # Arguments:
    #
    #   gl_available : Session-scoped GL probe fixture; skips this test on a GL-less box.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_hlr_on_sets_use_flag ( self, gl_available ):

        # With hidden_line_removal = True, the VTK renderer reports GetUseHiddenLineRemoval() == 1.

        renderer = self._started_renderer ( True )

        try:

            assert renderer.plotter.renderer.GetUseHiddenLineRemoval () == 1

        finally:

            renderer.close ()

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_hlr_off_clears_use_flag
    #
    # Description:
    #
    #   With hidden_line_removal = False, the VTK renderer reports GetUseHiddenLineRemoval() == 0.
    #
    # Arguments:
    #
    #   gl_available : Session-scoped GL probe fixture; skips this test on a GL-less box.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_hlr_off_clears_use_flag ( self, gl_available ):

        # With hidden_line_removal = False, the VTK renderer reports GetUseHiddenLineRemoval() == 0.

        renderer = self._started_renderer ( False )

        try:

            assert renderer.plotter.renderer.GetUseHiddenLineRemoval () == 0

        finally:

            renderer.close ()

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_default_renderer_has_hlr_off
    #
    # Description:
    #
    #   A renderer built from the bare swarm default (HLR unset) starts with HLR OFF. This ties the config default
    #   (group 1) to the live VTK state: the see-through wireframe look is preserved unless the user opts in.
    #
    # Arguments:
    #
    #   gl_available : Session-scoped GL probe fixture; skips this test on a GL-less box.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_default_renderer_has_hlr_off ( self, gl_available ):

        # A renderer built from the bare swarm default (HLR unset) starts with HLR OFF.

        config   = AppConfig.for_scene ( "swarm" ).with_overrides ( offscreen = True, window_size = ( 200, 200 ) )
        renderer = IsosurfaceRenderer ( config )
        renderer.start ()

        try:

            assert renderer.plotter.renderer.GetUseHiddenLineRemoval () == 0

        finally:

            renderer.close ()

#====================================================================================================
# Test group 5 - END-TO-END WIREFRAME EFFECT (GL, SKIPPABLE, optional): HLR changes the rendered edges.
#
# Render a real wireframe metaball offscreen with HLR off vs on. Both frames must be non-blank, and
# because HLR hides occluded back edges, the lit (white) edge-pixel count with HLR ON must be FEWER
# than with HLR OFF. Meshes are kept small (step 0.5); nothing is written to the repo.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestEndToEndWireframeEffect
#
# Description:
#
#   A real wireframe metaball renders FEWER lit edge pixels with HLR on than off (visible effect).
#-----------------------------------------------------------------------------------------------------------------------

class TestEndToEndWireframeEffect:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: _wireframe_edge_count
    #
    # Description:
    #
    #   Render the wireframe metaball offscreen with the given HLR setting; return the edge-pixel count.
    #
    # Arguments:
    #
    #   hidden_line_removal : The HLR flag to put on the config.
    #   mesh                : The metaball pyvista.PolyData to render.
    #   style               : The wireframe style.StyleState to apply.
    #
    # Returns:
    #
    #   ( edge_pixels, pixel_std ): the near-white edge-pixel count and the screenshot's std (a non-blank frame has
    #   std > 0).
    #-------------------------------------------------------------------------------------------------------------------

    def _wireframe_edge_count ( self, hidden_line_removal, mesh, style ):

        # Render the wireframe metaball offscreen with the given HLR setting; return the edge-pixel count.

        config = AppConfig.for_scene ( "swarm" ).with_overrides (
            offscreen           = True,
            window_size         = ( 200, 200 ),
            hidden_line_removal = hidden_line_removal,
        )

        renderer = IsosurfaceRenderer ( config )
        renderer.start ()

        try:

            renderer.set_camera ( style.view )
            renderer.set_mesh ( mesh, style )
            renderer.set_axes ( style )
            renderer.render ()

            image = renderer.plotter.screenshot ( return_img = True )

        finally:

            renderer.close ()

        pixels = np.asarray ( image )

        return _white_edge_pixel_count ( pixels ), float ( pixels.std () )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_hlr_reduces_wireframe_edge_pixels
    #
    # Description:
    #
    #   HLR ON hides occluded wireframe edges -> fewer lit edge pixels than HLR OFF; both non-blank. Renders the SAME
    #   wireframe metaball twice (HLR off, then on). Both frames must contain drawn edges (std > 0 and a positive edge
    #   count), and the HLR-on count must be strictly LESS than the HLR-off count (the occluded back edges are removed).
    #   Only the direction of the change is asserted; pixel exactness is NOT.
    #
    # Arguments:
    #
    #   gl_available : Session-scoped GL probe fixture; skips this test on a GL-less box.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_hlr_reduces_wireframe_edge_pixels ( self, gl_available ):

        # HLR ON hides occluded wireframe edges -> fewer lit edge pixels than HLR OFF; both non-blank.

        mesh  = _merged_blob_mesh ()
        style = swarm_style ( wireframe = True )      # white edges on black -> edge pixels are countable.

        off_edges, off_std = self._wireframe_edge_count ( False, mesh, style )
        on_edges, on_std   = self._wireframe_edge_count ( True, mesh, style )

        # Both frames drew something (non-blank) and contain wireframe edges.

        assert off_std > 0.0
        assert on_std > 0.0
        assert off_edges > 0
        assert on_edges > 0

        # HLR ON removes the occluded back edges -> strictly fewer lit edge pixels than OFF.

        assert on_edges < off_edges

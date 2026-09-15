#-----------------------------------------------------------------------------------------------------------------------
# Module:  test_cli.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Independent acceptance suite for gaussian_isosurfaces.cli plus the package surface.
#
#   This module is written by an INDEPENDENT VERIFIER for the CLI front end and the package public surface. It exercises
#   ONLY the public API - build_parser, build_config, run_scene, main - and the curated re-exports at the package root.
#   Every expected value is encoded here directly, NOT copied out of cli.py, so the test stays an independent oracle:
#
#   - Per-flag merge (test group 1): each flag maps onto exactly one AppConfig field, so parsing --frames 100 must yield
#     frames == 100, etc. The override is always chosen to DIFFER from the scene default so the assertion is meaningful.
#   - No-clobber crux (test group 2): with only --scene, the resolved config is
#     AppConfig.for_scene(scene).with_overrides(**flags) where every UNSET flag is None (and so is dropped by
#     AppConfig.with_overrides, leaving the per-scene default). The per-scene defaults compared against are read from
#     AppConfig.for_scene(...) itself - the authoritative source of truth - so the test does not re-encode every number.
#     The boolean toggles --offscreen / --wireframe / --oblique are explicitly checked to remain at the scene default
#     when omitted; this catches the store_true default-False clobber bug (if an unset toggle arrived as False rather
#     than None it would overwrite the scene default).
#   - Default movie filenames (test group 4): a bare --record (no path) resolves to cinematic.mp4 (cinematic) /
#     particle_swarm.mp4 (swarm); --record PATH and --output PATH both set movie_path to that path; neither flag => no
#     recording (None).
#   - Public surface (test group 5): the names GaussianField, contour_field, marching_cubes_field, CinematicScene,
#     SwarmScene, IsosurfaceRenderer, AppConfig, main must import directly from gaussian_isosurfaces, each being the
#     SAME object as its origin module's definition (identity, not just equality).
#
#   GL robustness: parsing / merge / surface tests are GL-free and run unconditionally. The CLI smoke tests that
#   actually RUN a scene offscreen depend on a session-scoped gl_available probe and skip (rather than fail) on a
#   GL-less box. All movie outputs go to pytest's tmp_path - never the repo. Frame counts are kept TINY (2) because the
#   swarm grid is 49^3.
#-----------------------------------------------------------------------------------------------------------------------

import os

import pytest

import pyvista as pv

import gaussian_isosurfaces
from gaussian_isosurfaces.config import AppConfig
from gaussian_isosurfaces.cli    import build_parser, build_config, run_scene, main


#----------------------------------------------------------------------------------------------------
# Independently encoded ground truth - the default movie filenames for a bare --record.
#
# Encoded here as literals, NOT imported from cli.py's DEFAULT_MOVIE_NAME, so the test is an
# independent oracle for the bare-record default-filename behaviour.
#----------------------------------------------------------------------------------------------------

EXPECTED_DEFAULT_MOVIE_NAME = {
    "cinematic": "cinematic.mp4",
    "swarm": "particle_swarm.mp4",
}

# The curated package-root re-exports. Each must be importable from the package root and be the SAME
# object as its origin module's definition.

EXPECTED_PUBLIC_NAMES = [
    "GaussianField",
    "contour_field",
    "marching_cubes_field",
    "CinematicScene",
    "SwarmScene",
    "IsosurfaceRenderer",
    "AppConfig",
    "main",
]


#-----------------------------------------------------------------------------------------------------------------------
# GL-availability gate
#
# Parsing / merge / surface tests are pure and run unconditionally. The CLI smoke tests that RUN a scene offscreen
# need a usable GL context; this session-scoped probe detects its absence once and lets those tests skip cleanly on a
# headless box instead of erroring.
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
#   parsing / merge / surface tests still run on a headless box.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.fixture ( scope = "session" )
def gl_available ():

    # Session-scoped GL probe; skips the test when offscreen rendering is unavailable.

    ok, reason = _probe_offscreen_rendering ()

    if not ok:

        pytest.skip ( reason )

    return True


#-----------------------------------------------------------------------------------------------------------------------
# Local merge helper - parse an argv and resolve it the way the CLI does (public API only).
#
# Uses ONLY the public build_parser / build_config; it does not reach into cli.py internals.
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: _config_from_argv
#
# Description:
#
#   Parse argv with the real parser and merge it into an AppConfig.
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

    # Parse argv with the real parser and merge it into an AppConfig.

    parser = build_parser ()
    args   = parser.parse_args ( argv )

    # Return the merged configuration to the caller.

    return build_config ( args )

#====================================================================================================
# Test group 1 - PER-FLAG MERGE: each CLI flag maps onto exactly one AppConfig field.
#
# Every override differs from the scene default so the assertion proves the flag was applied, not that
# it happened to coincide with the default.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestPerFlagMerge
#
# Description:
#
#   Each CLI flag maps onto its AppConfig field via build_config.
#-----------------------------------------------------------------------------------------------------------------------

class TestPerFlagMerge:

    def test_frames_override ( self ):

        # Swarm default frames = 600; 100 differs, so this proves the override applied.

        config = _config_from_argv ( [ "--scene", "swarm", "--frames", "100" ] )
        assert config.frames == 100

    def test_fps_override ( self ):

        # Swarm default fps = 60; 24 differs.

        config = _config_from_argv ( [ "--scene", "swarm", "--fps", "24" ] )
        assert config.fps == 24

    def test_resolution_override ( self ):

        # Swarm default resolution_step = 0.25; 0.5 differs.

        config = _config_from_argv ( [ "--scene", "swarm", "--resolution", "0.5" ] )
        assert config.resolution_step == 0.5

    def test_isovalue_override ( self ):

        # Default isovalue = 0.5; 0.7 differs.

        config = _config_from_argv ( [ "--scene", "swarm", "--isovalue", "0.7" ] )
        assert config.isovalue == 0.7

    def test_backend_override ( self ):

        # Default contour_backend = 'vtk'; 'skimage' differs.

        config = _config_from_argv ( [ "--scene", "swarm", "--backend", "skimage" ] )
        assert config.contour_backend == "skimage"

    def test_window_size_override_is_a_tuple ( self ):

        # --window-size W H -> window_size. A 2-int list must become a TUPLE (800, 600).

        config = _config_from_argv ( [ "--scene", "swarm", "--window-size", "800", "600" ] )
        assert config.window_size == ( 800, 600 )
        assert isinstance ( config.window_size, tuple )

    def test_offscreen_flag_sets_true ( self ):

        # --offscreen (flag) -> offscreen True (scene default is False).

        config = _config_from_argv ( [ "--scene", "swarm", "--offscreen" ] )
        assert config.offscreen is True

    def test_wireframe_flag_sets_true ( self ):

        # --wireframe (flag) -> wireframe True (scene default is False).

        config = _config_from_argv ( [ "--scene", "swarm", "--wireframe" ] )
        assert config.wireframe is True

    def test_oblique_flag_sets_true ( self ):

        # --oblique (flag) -> oblique True (scene default is False).

        config = _config_from_argv ( [ "--scene", "swarm", "--oblique" ] )
        assert config.oblique is True

#====================================================================================================
# Test group 2 - NO-CLOBBER OF SCENE DEFAULTS (the crux of the merge).
#
# With ONLY --scene, build_config must return EXACTLY the per-scene defaults. The per-scene defaults
# are read from AppConfig.for_scene(...) - the authoritative source of truth - so the test stays in
# lockstep with that source without re-encoding every number. The boolean-toggle assertions catch the
# store_true default-False clobber bug (an unset toggle must arrive as None, not False).
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestNoClobberOfSceneDefaults
#
# Description:
#
#   With only --scene, build_config reproduces the authoritative per-scene defaults exactly.
#-----------------------------------------------------------------------------------------------------------------------

class TestNoClobberOfSceneDefaults:

    def test_swarm_defaults_unchanged ( self ):

        expected = AppConfig.for_scene ( "swarm" )
        config   = _config_from_argv ( [ "--scene", "swarm" ] )

        # Every field of the merged config must equal the authoritative swarm default.

        assert config == expected

    def test_swarm_default_fields_spelled_out ( self ):

        config = _config_from_argv ( [ "--scene", "swarm" ] )

        # Spell out the swarm defaults so a regression names the exact field.

        assert config.frames == 600
        assert config.fps == 60
        assert config.resolution_step == 0.25
        assert config.isovalue == 0.5
        assert config.contour_backend == "vtk"
        assert config.movie_path is None
        assert config.window_size == ( 1048, 800 )
        assert config.variance == 1.0
        assert config.half_extent == 6.0
        assert config.projection == "orthographic"

    def test_swarm_booleans_not_clobbered ( self ):

        config = _config_from_argv ( [ "--scene", "swarm" ] )

        # CRITICAL: an unset toggle must NOT clobber the scene default. If --offscreen / --wireframe /
        # --oblique used the argparse default of False (rather than None) they would arrive as False and
        # overwrite the scene default here. These must stay at the swarm default of False.

        assert config.offscreen is False
        assert config.wireframe is False
        assert config.oblique is False

    def test_cinematic_defaults_unchanged ( self ):

        expected = AppConfig.for_scene ( "cinematic" )
        config   = _config_from_argv ( [ "--scene", "cinematic" ] )

        assert config == expected

    def test_cinematic_default_fields_spelled_out ( self ):

        config = _config_from_argv ( [ "--scene", "cinematic" ] )

        # Spell out the cinematic defaults.

        assert config.frames == 1200
        assert config.fps == 20
        assert config.resolution_step is None
        assert config.isovalue == 0.5
        assert config.contour_backend == "vtk"
        assert config.movie_path is None
        assert config.window_size == ( 1048, 800 )
        assert config.variance == 1.25
        assert config.half_extent == 8.0
        assert config.projection == "perspective"

    def test_cinematic_booleans_not_clobbered ( self ):

        config = _config_from_argv ( [ "--scene", "cinematic" ] )

        # Same clobber guard for the cinematic scene.

        assert config.offscreen is False
        assert config.wireframe is False
        assert config.oblique is False

    def test_single_override_leaves_rest_at_default ( self ):

        # A single override must apply and leave every OTHER field at the swarm default. This is the
        # no-clobber crux in miniature: overriding frames must not disturb fps / resolution / toggles.

        expected = AppConfig.for_scene ( "swarm" )
        config   = _config_from_argv ( [ "--scene", "swarm", "--frames", "7" ] )

        assert config.frames == 7
        assert config.fps == expected.fps
        assert config.resolution_step == expected.resolution_step
        assert config.isovalue == expected.isovalue
        assert config.contour_backend == expected.contour_backend
        assert config.offscreen == expected.offscreen
        assert config.wireframe == expected.wireframe
        assert config.oblique == expected.oblique
        assert config.window_size == expected.window_size
        assert config.projection == expected.projection

#====================================================================================================
# Test group 3 - --scene is REQUIRED: argparse errors out (SystemExit) when omitted.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestSceneRequired
#
# Description:
#
#   The --scene selector is required; omitting it is an argparse error (SystemExit).
#-----------------------------------------------------------------------------------------------------------------------

class TestSceneRequired:

    def test_missing_scene_raises_systemexit ( self ):

        parser = build_parser ()

        # --scene is REQUIRED. argparse calls parser.error -> SystemExit on a missing flag.

        with pytest.raises ( SystemExit ):
            parser.parse_args ( [] )

    def test_missing_scene_with_other_flags_raises_systemexit ( self ):

        parser = build_parser ()

        # Even with other valid flags present, a missing --scene is still an error.

        with pytest.raises ( SystemExit ):
            parser.parse_args ( [ "--frames", "10" ] )

    def test_invalid_scene_choice_raises_systemexit ( self ):

        parser = build_parser ()

        # An unrecognised choice is also an argparse error (choices = cinematic / swarm).

        with pytest.raises ( SystemExit ):
            parser.parse_args ( [ "--scene", "nope" ] )

#====================================================================================================
# Test group 4 - --record / --output -> movie_path (default filenames + path variants).
#
# Bare --record resolves to the per-scene default filename; --record PATH / --output PATH set the
# given path; neither flag => no recording (movie_path None).
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestMoviePathResolution
#
# Description:
#
#   movie_path resolution: bare --record -> default name; PATH variants -> the given path.
#-----------------------------------------------------------------------------------------------------------------------

class TestMoviePathResolution:

    def test_bare_record_swarm_uses_default_filename ( self ):

        # Bare --record on swarm -> 'particle_swarm.mp4'.

        config = _config_from_argv ( [ "--scene", "swarm", "--record" ] )
        assert config.movie_path == EXPECTED_DEFAULT_MOVIE_NAME [ "swarm" ]

    def test_bare_record_cinematic_uses_default_filename ( self ):

        # Bare --record on cinematic -> 'cinematic.mp4'.

        config = _config_from_argv ( [ "--scene", "cinematic", "--record" ] )
        assert config.movie_path == EXPECTED_DEFAULT_MOVIE_NAME [ "cinematic" ]

    def test_record_with_path_uses_that_path ( self ):

        # --record PATH sets movie_path to exactly that path.

        config = _config_from_argv ( [ "--scene", "swarm", "--record", "foo.mp4" ] )
        assert config.movie_path == "foo.mp4"

    def test_output_sets_movie_path ( self ):

        # --output PATH sets movie_path to that path.

        config = _config_from_argv ( [ "--scene", "swarm", "--output", "bar.mp4" ] )
        assert config.movie_path == "bar.mp4"

    def test_no_record_flag_means_no_recording ( self ):

        # Neither --record nor --output => no recording (movie_path stays None, the scene default).

        config = _config_from_argv ( [ "--scene", "swarm" ] )
        assert config.movie_path is None

#====================================================================================================
# Test group 5 - PUBLIC SURFACE (curated re-exports): identity, __all__, SCENES registry.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestPublicSurface
#
# Description:
#
#   The curated names import from the package root and are the SAME objects as their origins.
#-----------------------------------------------------------------------------------------------------------------------

class TestPublicSurface:

    def test_all_public_names_importable ( self ):

        # Every curated name must be an attribute of the package root.

        for name in EXPECTED_PUBLIC_NAMES:

            assert hasattr ( gaussian_isosurfaces, name ), f"missing public name: {name}"

    def test_gaussian_field_identity ( self ):

        # Identity, not just equality: the re-export must BE field.GaussianField.

        assert gaussian_isosurfaces.GaussianField is gaussian_isosurfaces.field.GaussianField

    def test_contour_field_identity ( self ):

        assert gaussian_isosurfaces.contour_field is gaussian_isosurfaces.isosurface.contour_field

    def test_marching_cubes_field_identity ( self ):

        assert gaussian_isosurfaces.marching_cubes_field is gaussian_isosurfaces.isosurface.marching_cubes_field

    def test_cinematic_scene_identity ( self ):

        assert gaussian_isosurfaces.CinematicScene is gaussian_isosurfaces.scenes.CinematicScene

    def test_swarm_scene_identity ( self ):

        assert gaussian_isosurfaces.SwarmScene is gaussian_isosurfaces.scenes.SwarmScene

    def test_isosurface_renderer_identity ( self ):

        assert gaussian_isosurfaces.IsosurfaceRenderer is gaussian_isosurfaces.renderer.IsosurfaceRenderer

    def test_app_config_identity ( self ):

        assert gaussian_isosurfaces.AppConfig is gaussian_isosurfaces.config.AppConfig

    def test_main_identity ( self ):

        assert gaussian_isosurfaces.main is gaussian_isosurfaces.cli.main

    def test_all_contains_curated_names_plus_version ( self ):

        public_all = set ( gaussian_isosurfaces.__all__ )

        # __all__ must advertise every curated name plus __version__.

        for name in EXPECTED_PUBLIC_NAMES:

            assert name in public_all, f"{name} missing from __all__"

        assert "__version__" in public_all

    def test_version_is_a_string ( self ):

        # __version__ must be exposed as a string.

        assert isinstance ( gaussian_isosurfaces.__version__, str )

#====================================================================================================
# Test group 6 - SCENES registry: name -> class mapping covers both scenes.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestScenesRegistry
#
# Description:
#
#   scenes.SCENES maps both scene names to the correct concrete BaseScene subclasses.
#-----------------------------------------------------------------------------------------------------------------------

class TestScenesRegistry:

    def test_registry_has_both_scenes ( self ):

        registry = gaussian_isosurfaces.scenes.SCENES

        # Both --scene choices must be registered.

        assert "cinematic" in registry
        assert "swarm" in registry

    def test_registry_maps_to_correct_classes ( self ):

        registry = gaussian_isosurfaces.scenes.SCENES

        # The registry values must be the same classes exposed on the package root.

        assert registry [ "cinematic" ] is gaussian_isosurfaces.CinematicScene
        assert registry [ "swarm" ] is gaussian_isosurfaces.SwarmScene

#====================================================================================================
# Test group 7 - default_config NON-DIVERGENCE: each scene delegates to AppConfig.for_scene.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestDefaultConfigNonDivergence
#
# Description:
#
#   SceneClass.default_config() must equal AppConfig.for_scene(<its name>) exactly.
#-----------------------------------------------------------------------------------------------------------------------

class TestDefaultConfigNonDivergence:

    def test_cinematic_default_config ( self ):

        assert gaussian_isosurfaces.CinematicScene.default_config () == AppConfig.for_scene ( "cinematic" )

    def test_swarm_default_config ( self ):

        assert gaussian_isosurfaces.SwarmScene.default_config () == AppConfig.for_scene ( "swarm" )

#====================================================================================================
# Test group 8 - run_scene dispatch (GL-free): build_config picks the right SCENES class.
#
# This does NOT render; it only proves build_config(scene) resolves to the registry class run_scene
# would look up, so dispatch is verified without a GL context.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestRunSceneDispatch
#
# Description:
#
#   build_config resolves the scene name to the matching SCENES registry class.
#-----------------------------------------------------------------------------------------------------------------------

class TestRunSceneDispatch:

    def test_build_config_selects_cinematic_class ( self ):

        config   = _config_from_argv ( [ "--scene", "cinematic" ] )
        registry = gaussian_isosurfaces.scenes.SCENES

        # run_scene looks up SCENES[config.scene]; that must be CinematicScene here.

        assert registry [ config.scene ] is gaussian_isosurfaces.CinematicScene

    def test_build_config_selects_swarm_class ( self ):

        config   = _config_from_argv ( [ "--scene", "swarm" ] )
        registry = gaussian_isosurfaces.scenes.SCENES

        assert registry [ config.scene ] is gaussian_isosurfaces.SwarmScene

#====================================================================================================
# Test group 9 - CLI SMOKE per scene (GL, SKIPPABLE): main() runs offscreen and writes a real MP4.
#
# Frame counts are kept TINY (2) - the swarm grid is 49^3. Outputs go to tmp_path. We check structure,
# not pixels: assert the exit code is 0 and a non-trivial MP4 exists.
#====================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Class: TestCliSmoke
#
# Description:
#
#   main() drives the full path offscreen and produces a non-trivial MP4 (gated on GL).
#-----------------------------------------------------------------------------------------------------------------------

class TestCliSmoke:

    def test_cinematic_smoke_writes_mp4 ( self, gl_available, tmp_path ):

        movie_path = tmp_path / "cinematic_smoke.mp4"

        exit_code = main (
            [
                "--scene", "cinematic",
                "--offscreen",
                "--frames", "2",
                "--window-size", "200", "200",
                "--output", str ( movie_path ),
            ]
        )

        # main returns 0 on success and the MP4 exists and is > ~1 KB (a real stream, not empty).

        assert exit_code == 0
        assert movie_path.exists ()
        assert os.path.getsize ( movie_path ) > 1024

    def test_swarm_smoke_writes_mp4 ( self, gl_available, tmp_path ):

        movie_path = tmp_path / "swarm_smoke.mp4"

        exit_code = main (
            [
                "--scene", "swarm",
                "--offscreen",
                "--frames", "2",
                "--window-size", "200", "200",
                "--output", str ( movie_path ),
            ]
        )

        assert exit_code == 0
        assert movie_path.exists ()
        assert os.path.getsize ( movie_path ) > 1024

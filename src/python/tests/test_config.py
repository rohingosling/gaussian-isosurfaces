#-----------------------------------------------------------------------------------------------------------------------
# Module:  test_config.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Independent verification of gaussian_isosurfaces.config. This module is an INDEPENDENT VERIFIER: it does not import
#   or rely on any private internals of config.py. Every expected value is re-derived from the two scene definitions and
#   hard-coded here as literal ground truth, NOT read back from config.py's own module constants. The tests then assert
#   config.py reproduces those numbers exactly.
#
#   Independently encoded expected values:
#
#   Cinematic scene (Scene A):
#     range / half_extent = 8, variance = 1.25, isovalue = 0.5, fps = 20, frames = 1200, resolution_step = None,
#     grid_color = (0.0, 0.75, 0.0), window_size = (1048, 800), projection = 'perspective'.
#
#   Swarm scene (Scene B):
#     range / half_extent = 6, variance = 1.0, isovalue = 0.5, fps = 60, frames = 600, resolution_step = 0.25,
#     grid_color = (0.0, 0.5, 0.0), window_size = (1048, 800), projection = 'orthographic', wireframe = False,
#     oblique = False.
#-----------------------------------------------------------------------------------------------------------------------

import dataclasses

import pytest

from gaussian_isosurfaces.config import AppConfig, RenderConfig


# ---------------------------------------------------------------------------------------------------------------------
# Independently encoded expected values - hard-coded ground truth, NOT read from config.py.
# ---------------------------------------------------------------------------------------------------------------------

# Cinematic scene (Scene A).

EXPECTED_CINEMATIC = {
    "half_extent": 8.0,
    "variance": 1.25,
    "isovalue": 0.5,
    "fps": 20,
    "frames": 1200,
    "resolution_step": None,
    "grid_color": ( 0.0, 0.75, 0.0 ),
    "window_size": ( 1048, 800 ),
    "projection": "perspective",
}

# Swarm scene (Scene B).

EXPECTED_SWARM = {
    "half_extent": 6.0,
    "variance": 1.0,
    "isovalue": 0.5,
    "fps": 60,
    "frames": 600,
    "resolution_step": 0.25,
    "grid_color": ( 0.0, 0.5, 0.0 ),
    "window_size": ( 1048, 800 ),
    "projection": "orthographic",
    "wireframe": False,
    "oblique": False,
}


#-----------------------------------------------------------------------------------------------------------------------
# Class: TestCinematicDefaults
#
# Description:
#
#   Cinematic per-scene defaults. AppConfig.for_scene('cinematic') matches the cinematic scene default table exactly.
#-----------------------------------------------------------------------------------------------------------------------

class TestCinematicDefaults:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_scene_name
    #
    # Description:
    #
    #   Verify the scene name on the cinematic config.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_scene_name ( self ):

        config = AppConfig.for_scene ( "cinematic" )
        assert config.scene == "cinematic"

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_half_extent
    #
    # Description:
    #
    #   Verify the cinematic half-extent default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_half_extent ( self ):

        config = AppConfig.for_scene ( "cinematic" )

        # Cinematic: range = 8 (cube half-extent). Exposed as half_extent.

        assert config.half_extent == EXPECTED_CINEMATIC [ "half_extent" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_range_alias_matches_half_extent
    #
    # Description:
    #
    #   Verify the range alias matches the half-extent on the cinematic config.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_range_alias_matches_half_extent ( self ):

        config = AppConfig.for_scene ( "cinematic" )

        # The MATLAB scripts call the half-extent 'range'; config exposes a range alias.

        assert config.range == EXPECTED_CINEMATIC [ "half_extent" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_variance
    #
    # Description:
    #
    #   Verify the cinematic variance default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_variance ( self ):

        config = AppConfig.for_scene ( "cinematic" )

        # Cinematic: v = 1.25 (MATLAB comment says 1.0 but 1.25 is used).

        assert config.variance == EXPECTED_CINEMATIC [ "variance" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_isovalue
    #
    # Description:
    #
    #   Verify the cinematic isovalue default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_isovalue ( self ):

        config = AppConfig.for_scene ( "cinematic" )
        assert config.isovalue == EXPECTED_CINEMATIC [ "isovalue" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_fps
    #
    # Description:
    #
    #   Verify the cinematic fps default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_fps ( self ):

        config = AppConfig.for_scene ( "cinematic" )

        # Cinematic fps = 20.

        assert config.fps == EXPECTED_CINEMATIC [ "fps" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_frames
    #
    # Description:
    #
    #   Verify the cinematic frame budget default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_frames ( self ):

        config = AppConfig.for_scene ( "cinematic" )

        # Cinematic frames = 1200 (fps * 60).

        assert config.frames == EXPECTED_CINEMATIC [ "frames" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_resolution_step_is_none
    #
    # Description:
    #
    #   Verify the cinematic resolution step default is None.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_resolution_step_is_none ( self ):

        config = AppConfig.for_scene ( "cinematic" )

        # Cinematic uses the per-band schedule => resolution_step default is None.

        assert config.resolution_step is None

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_grid_color
    #
    # Description:
    #
    #   Verify the cinematic grid / axis colour default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_grid_color ( self ):

        config = AppConfig.for_scene ( "cinematic" )

        # Cinematic: grid / axis colour [0.0 0.75 0.0] (green).

        assert config.grid_color == EXPECTED_CINEMATIC [ "grid_color" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_window_size
    #
    # Description:
    #
    #   Verify the cinematic window size default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_window_size ( self ):

        config = AppConfig.for_scene ( "cinematic" )
        assert config.window_size == EXPECTED_CINEMATIC [ "window_size" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_projection
    #
    # Description:
    #
    #   Verify the cinematic projection default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_projection ( self ):

        config = AppConfig.for_scene ( "cinematic" )

        # Cinematic uses default perspective projection.

        assert config.projection == EXPECTED_CINEMATIC [ "projection" ]


#-----------------------------------------------------------------------------------------------------------------------
# Class: TestSwarmDefaults
#
# Description:
#
#   Swarm per-scene defaults. AppConfig.for_scene('swarm') matches the swarm scene default table exactly.
#-----------------------------------------------------------------------------------------------------------------------

class TestSwarmDefaults:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_scene_name
    #
    # Description:
    #
    #   Verify the scene name on the swarm config.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_scene_name ( self ):

        config = AppConfig.for_scene ( "swarm" )
        assert config.scene == "swarm"

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_half_extent
    #
    # Description:
    #
    #   Verify the swarm half-extent default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_half_extent ( self ):

        config = AppConfig.for_scene ( "swarm" )

        # Swarm: range = 6 (cube half-extent). Exposed as half_extent.

        assert config.half_extent == EXPECTED_SWARM [ "half_extent" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_range_alias_matches_half_extent
    #
    # Description:
    #
    #   Verify the range alias matches the half-extent on the swarm config.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_range_alias_matches_half_extent ( self ):

        config = AppConfig.for_scene ( "swarm" )
        assert config.range == EXPECTED_SWARM [ "half_extent" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_variance
    #
    # Description:
    #
    #   Verify the swarm variance default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_variance ( self ):

        config = AppConfig.for_scene ( "swarm" )

        # Swarm: v = 1.0.

        assert config.variance == EXPECTED_SWARM [ "variance" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_isovalue
    #
    # Description:
    #
    #   Verify the swarm isovalue default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_isovalue ( self ):

        config = AppConfig.for_scene ( "swarm" )
        assert config.isovalue == EXPECTED_SWARM [ "isovalue" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_fps
    #
    # Description:
    #
    #   Verify the swarm recording fps default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_fps ( self ):

        config = AppConfig.for_scene ( "swarm" )

        # Swarm recording fps = 60.

        assert config.fps == EXPECTED_SWARM [ "fps" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_frames
    #
    # Description:
    #
    #   Verify the swarm frame budget default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_frames ( self ):

        config = AppConfig.for_scene ( "swarm" )

        # Swarm frame budget = 600.

        assert config.frames == EXPECTED_SWARM [ "frames" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_resolution_step
    #
    # Description:
    #
    #   Verify the swarm resolution step default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_resolution_step ( self ):

        config = AppConfig.for_scene ( "swarm" )

        # Swarm: resolutionFactor = 2/8 = 0.25 (constant step).

        assert config.resolution_step == EXPECTED_SWARM [ "resolution_step" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_grid_color
    #
    # Description:
    #
    #   Verify the swarm grid / axis colour default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_grid_color ( self ):

        config = AppConfig.for_scene ( "swarm" )

        # Swarm: grid / axis colour [0.0 0.5 0.0] (different green from Scene A).

        assert config.grid_color == EXPECTED_SWARM [ "grid_color" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_window_size
    #
    # Description:
    #
    #   Verify the swarm window size default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_window_size ( self ):

        config = AppConfig.for_scene ( "swarm" )

        # Swarm: Position [200 200 1048 800] => window_size (1048, 800).

        assert config.window_size == EXPECTED_SWARM [ "window_size" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_projection
    #
    # Description:
    #
    #   Verify the swarm projection default.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_projection ( self ):

        config = AppConfig.for_scene ( "swarm" )

        # Swarm: orthographic projection.

        assert config.projection == EXPECTED_SWARM [ "projection" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_wireframe_default_false
    #
    # Description:
    #
    #   Verify the swarm wireframe default is False.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_wireframe_default_false ( self ):

        config = AppConfig.for_scene ( "swarm" )

        # Swarm: wireFrame default false.

        assert config.wireframe is False

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_oblique_default_false
    #
    # Description:
    #
    #   Verify the swarm oblique default is False.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_oblique_default_false ( self ):

        config = AppConfig.for_scene ( "swarm" )

        # Swarm: obliqueView default false.

        assert config.oblique is False


#-----------------------------------------------------------------------------------------------------------------------
# Class: TestUnknownScene
#
# Description:
#
#   Unknown scene names. An unrecognised scene name is rejected by raising ValueError.
#-----------------------------------------------------------------------------------------------------------------------

class TestUnknownScene:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_unknown_scene_raises
    #
    # Description:
    #
    #   Verify that an unrecognised scene name raises ValueError.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_unknown_scene_raises ( self ):

        with pytest.raises ( ValueError ):
            AppConfig.for_scene ( "does-not-exist" )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_empty_scene_raises
    #
    # Description:
    #
    #   Verify that an empty scene name raises ValueError.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_empty_scene_raises ( self ):

        with pytest.raises ( ValueError ):
            AppConfig.for_scene ( "" )


#-----------------------------------------------------------------------------------------------------------------------
# Class: TestWithOverrides
#
# Description:
#
#   with_overrides merge semantics. with_overrides merges concrete values, ignores None, and rejects unknown fields.
#-----------------------------------------------------------------------------------------------------------------------

class TestWithOverrides:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_merges_overrides
    #
    # Description:
    #
    #   Verify that overridden fields take the new values.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_merges_overrides ( self ):

        base     = AppConfig.for_scene ( "swarm" )
        modified = base.with_overrides ( frames = 120, wireframe = True )

        # Overridden fields take the new values.

        assert modified.frames == 120
        assert modified.wireframe is True

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_leaves_other_fields_at_defaults
    #
    # Description:
    #
    #   Verify that non-overridden fields keep the swarm scene defaults.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_leaves_other_fields_at_defaults ( self ):

        base     = AppConfig.for_scene ( "swarm" )
        modified = base.with_overrides ( frames = 120, wireframe = True )

        # Non-overridden fields keep the swarm scene defaults.

        assert modified.half_extent == EXPECTED_SWARM [ "half_extent" ]
        assert modified.variance == EXPECTED_SWARM [ "variance" ]
        assert modified.fps == EXPECTED_SWARM [ "fps" ]
        assert modified.resolution_step == EXPECTED_SWARM [ "resolution_step" ]
        assert modified.grid_color == EXPECTED_SWARM [ "grid_color" ]
        assert modified.projection == EXPECTED_SWARM [ "projection" ]
        assert modified.oblique is False

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_does_not_mutate_original
    #
    # Description:
    #
    #   Verify that the original config is unchanged (immutable, returns a new instance).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_does_not_mutate_original ( self ):

        base     = AppConfig.for_scene ( "swarm" )
        modified = base.with_overrides ( frames = 120 )

        # The original is unchanged (immutable, returns a new instance).

        assert base.frames == EXPECTED_SWARM [ "frames" ]
        assert modified.frames == 120
        assert modified is not base

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_none_override_is_ignored
    #
    # Description:
    #
    #   Verify that a None-valued override does not clobber the scene default (unset CLI flag).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_none_override_is_ignored ( self ):

        base = AppConfig.for_scene ( "swarm" )

        # A None-valued override must NOT clobber the scene default (unset CLI flag).

        modified = base.with_overrides ( frames = None )
        assert modified.frames == EXPECTED_SWARM [ "frames" ]

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_none_override_ignored_while_others_apply
    #
    # Description:
    #
    #   Verify that None is skipped while a concrete override still applies.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_none_override_ignored_while_others_apply ( self ):

        base     = AppConfig.for_scene ( "swarm" )
        modified = base.with_overrides ( frames = None, wireframe = True )

        # None is skipped; the concrete override still applies.

        assert modified.frames == EXPECTED_SWARM [ "frames" ]
        assert modified.wireframe is True

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_unknown_kwarg_raises
    #
    # Description:
    #
    #   Verify that an unknown field name fails loudly rather than being silently dropped.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_unknown_kwarg_raises ( self ):

        base = AppConfig.for_scene ( "swarm" )

        # An unknown field name must fail loudly rather than be silently dropped.

        with pytest.raises ( ( TypeError, ValueError ) ):
            base.with_overrides ( not_a_real_field = 123 )


#-----------------------------------------------------------------------------------------------------------------------
# Class: TestImmutability
#
# Description:
#
#   Immutability - the dataclass is frozen. AppConfig (and RenderConfig) are frozen: attribute assignment is rejected.
#-----------------------------------------------------------------------------------------------------------------------

class TestImmutability:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_app_config_is_frozen
    #
    # Description:
    #
    #   Verify that assigning to an AppConfig attribute raises FrozenInstanceError.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_app_config_is_frozen ( self ):

        config = AppConfig.for_scene ( "cinematic" )
        with pytest.raises ( dataclasses.FrozenInstanceError ):
            config.frames = 999

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_app_config_grid_color_frozen
    #
    # Description:
    #
    #   Verify that assigning to the AppConfig grid_color attribute raises FrozenInstanceError.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_app_config_grid_color_frozen ( self ):

        config = AppConfig.for_scene ( "cinematic" )
        with pytest.raises ( dataclasses.FrozenInstanceError ):
            config.grid_color = ( 1.0, 1.0, 1.0 )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_render_config_is_frozen
    #
    # Description:
    #
    #   Verify that assigning to a RenderConfig attribute raises FrozenInstanceError.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_render_config_is_frozen ( self ):

        config        = AppConfig.for_scene ( "cinematic" )
        render_config = config.render_config ()
        with pytest.raises ( dataclasses.FrozenInstanceError ):
            render_config.projection = "orthographic"


#-----------------------------------------------------------------------------------------------------------------------
# Class: TestRenderConfig
#
# Description:
#
#   RenderConfig - the rendering-specific subset. RenderConfig is importable and exposes the rendering fields
#   (background_color, grid_color, window_size, projection).
#-----------------------------------------------------------------------------------------------------------------------

class TestRenderConfig:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_render_config_importable
    #
    # Description:
    #
    #   Verify that RenderConfig is part of the public surface.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_render_config_importable ( self ):

        # RenderConfig is part of the public surface.

        assert RenderConfig is not None

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_render_config_exposes_documented_fields
    #
    # Description:
    #
    #   Verify that the rendering fields ( background_color, grid_color, window_size, projection ) are all present.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_render_config_exposes_documented_fields ( self ):

        # The rendering fields ( background_color, grid_color, window_size, projection ) must all be present.

        field_names = { field.name for field in dataclasses.fields ( RenderConfig ) }
        assert { "background_color", "grid_color", "window_size", "projection" } <= field_names

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_render_config_from_cinematic
    #
    # Description:
    #
    #   Verify that the rendering subset carries the cinematic render values.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_render_config_from_cinematic ( self ):

        config        = AppConfig.for_scene ( "cinematic" )
        render_config = config.render_config ()

        # The rendering subset must carry the cinematic render values.

        assert render_config.grid_color == EXPECTED_CINEMATIC [ "grid_color" ]
        assert render_config.window_size == EXPECTED_CINEMATIC [ "window_size" ]
        assert render_config.projection == EXPECTED_CINEMATIC [ "projection" ]
        assert render_config.background_color == "black"

    #-------------------------------------------------------------------------------------------------------------------
    # Function: test_render_config_from_swarm
    #
    # Description:
    #
    #   Verify that the rendering subset carries the swarm render values.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def test_render_config_from_swarm ( self ):

        config        = AppConfig.for_scene ( "swarm" )
        render_config = config.render_config ()

        # The rendering subset must carry the swarm render values.

        assert render_config.grid_color == EXPECTED_SWARM [ "grid_color" ]
        assert render_config.window_size == EXPECTED_SWARM [ "window_size" ]
        assert render_config.projection == EXPECTED_SWARM [ "projection" ]
        assert render_config.background_color == "black"

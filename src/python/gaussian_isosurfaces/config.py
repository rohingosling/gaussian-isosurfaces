#-----------------------------------------------------------------------------------------------------------------------
# Module:  config.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Typed, immutable application configuration - the single source of truth. Centralises every MATLAB magic number
#   (domain range, resolution step, variance v, isovalue, fps, frame budget, colours, window size, projection) as frozen
#   dataclasses with per-scene defaults and a CLI-override merge, so the scenes stay focused on motion and style.
#
#   Two frozen dataclasses are exposed:
#
#   - AppConfig    - the single source of truth. It carries the full set of scene + render fields, supplies
#     authoritative per-scene defaults via AppConfig.for_scene, and merges CLI overrides via AppConfig.with_overrides.
#   - RenderConfig - a small, focused view of just the rendering-specific fields (background colour, grid colour, window
#     size, projection). AppConfig folds these render fields in directly so it remains the single source of truth, and
#     exposes the RenderConfig subset on demand via AppConfig.render_config for code that only cares about presentation
#     (e.g. the renderer).
#
#   This module is intentionally PURE: it imports nothing from PyVista or VTK, so it can be used by tests and the CLI
#   without pulling in the rendering stack.
#
#   The authoritative per-scene defaults are taken verbatim from the two MATLAB animation scripts -
#   Gaussian3DAnimation.m for the cinematic scene, Gaussian3DTest01.m for the swarm scene. The cinematic per-band
#   resolution / style / camera schedule is keyframe data held in style.py; a resolution_step of None here means
#   "use that per-band schedule".
#-----------------------------------------------------------------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass, fields, replace


# ---------------------------------------------------------------------------------------------------------------------
# Type aliases.
#
#   An RGB colour is a 3-tuple of floats in [0, 1] (MATLAB colour-vector convention, e.g.
#   [0.0 0.75 0.0]). A window size is a (width, height) pixel pair.
# ---------------------------------------------------------------------------------------------------------------------

RgbColor   = tuple [ float, float, float ]
WindowSize = tuple [ int, int ]


# ---------------------------------------------------------------------------------------------------------------------
# Module constants - the authoritative MATLAB magic numbers, named once.
# ---------------------------------------------------------------------------------------------------------------------

# Shared isosurface threshold. Fixed at 0.5 in both scenes.

DEFAULT_ISOVALUE = 0.5

# Shared window size (MATLAB figure Position [200 200 1048 800] -> width x height).

DEFAULT_WINDOW_SIZE: WindowSize = ( 1048, 800 )

# Both scenes use a black figure / axes background.

DEFAULT_BACKGROUND_COLOR = "black"

# Default contour engine: VTK's Marching Cubes contour filter is the default backend.

DEFAULT_CONTOUR_BACKEND = "vtk"

# Hidden-line removal (the MATLAB 'hidden on/off'): default OFF to preserve the see-through
# wireframe look. ON hides wireframe edges occluded by the surface; mainly a wireframe concern.

DEFAULT_HIDDEN_LINE_REMOVAL = False

# Cinematic scene (Scene A) defaults - from Gaussian3DAnimation.m.

CINEMATIC_RANGE      = 8.0
CINEMATIC_VARIANCE   = 1.25
CINEMATIC_FPS        = 20
CINEMATIC_FRAMES     = 1200
CINEMATIC_RESOLUTION = None                 # None -> use the per-band schedule in style.py.
CINEMATIC_GRID_COLOR = ( 0.0, 0.75, 0.0 )   # Green grid / axis colour.
CINEMATIC_PROJECTION = "perspective"        # Cinematic uses the default perspective projection.

# Swarm scene (Scene B) defaults - from Gaussian3DTest01.m.

SWARM_RANGE      = 6.0
SWARM_VARIANCE   = 1.0
SWARM_FPS        = 60
SWARM_FRAMES     = 600
SWARM_RESOLUTION = 0.25              # resolutionFactor = 2 / 8; constant step.
SWARM_GRID_COLOR = ( 0.0, 0.5, 0.0 )   # Green (note: different green from Scene A).
SWARM_PROJECTION = "orthographic"   # MATLAB set(gca,'Projection','orthographic').

# Recognised scene names. These strings are the keys the scene registry is keyed by, so they must match it exactly.

SCENE_CINEMATIC = "cinematic"
SCENE_SWARM     = "swarm"

# Recognised projection modes.

PROJECTION_PERSPECTIVE  = "perspective"
PROJECTION_ORTHOGRAPHIC = "orthographic"


#-----------------------------------------------------------------------------------------------------------------------
# Class: RenderConfig
#
# Description:
#
#   The rendering-specific subset of the configuration:
#
#   - Holds exactly the four presentation concerns the renderer needs and nothing else.
#   - These same fields are folded into AppConfig (which remains the single source of truth).
#   - Extracted from an AppConfig on demand via AppConfig.render_config.
#
# Attributes:
#
#   background_color : Figure / axes background colour name (default 'black').
#   grid_color       : Grid / axis line colour as an RGB triple in [0, 1].
#   window_size      : Interactive / render image size as ( width, height ) in pixels.
#   projection       : Camera projection, 'perspective' or 'orthographic'.
#-----------------------------------------------------------------------------------------------------------------------

@dataclass ( frozen = True )
class RenderConfig:

    background_color: str        = DEFAULT_BACKGROUND_COLOR
    grid_color:       RgbColor   = CINEMATIC_GRID_COLOR
    window_size:      WindowSize = DEFAULT_WINDOW_SIZE
    projection:       str        = PROJECTION_PERSPECTIVE


#-----------------------------------------------------------------------------------------------------------------------
# Class: AppConfig
#
# Description:
#
#   Immutable application configuration - the single source of truth for the MATLAB magic numbers. One frozen dataclass
#   carries every parameter both scenes need, grouped as:
#
#   - Simulation parameters - domain range, variance, isovalue, fps, frame budget, resolution step, contour backend.
#   - Output parameters      - movie path, offscreen flag.
#   - Swarm style toggles    - wireframe, oblique.
#   - Rendering parameters   - grid colour, window size, background colour, projection.
#
#   The render fields are folded in here directly so this dataclass stays the single source of truth; render_config
#   exposes them as a RenderConfig for presentation-only code.
#
#   Construct per-scene defaults with for_scene, then layer CLI overrides on top with with_overrides.
#
# Attributes:
#
#   scene               : Scene selector, 'cinematic' or 'swarm'.
#   half_extent         : Cube half-extent (the MATLAB range); axes span [-half_extent, +half_extent].
#   variance            : Gaussian variance parameter v passed to every kernel.
#   isovalue            : Isosurface threshold (default 0.5; the visual contract).
#   fps                 : Animation + recording frame rate.
#   frames              : Frame budget / stop condition.
#   resolution_step     : Mesh step; None for the cinematic per-band schedule, 0.25 for swarm.
#   contour_backend     : Contour engine, 'vtk' (default) or 'skimage'.
#   movie_path          : MP4 output path; None means no recording.
#   offscreen           : Headless render (frame count is authoritative when True).
#   wireframe           : Swarm: white wireframe instead of blue Phong.
#   oblique             : Swarm: oblique view (45, 22.5) instead of (0, 0).
#   grid_color          : Grid / axis line colour as an RGB triple in [0, 1].
#   window_size         : Interactive / render image size as ( width, height ) in pixels.
#   background_color    : Figure / axes background colour name.
#   projection          : Camera projection, 'perspective' or 'orthographic'.
#   hidden_line_removal : Hidden-line removal (MATLAB hidden on/off); default False (off). When True, wireframe edges
#                         occluded by the surface are hidden; mainly a wireframe concern.
#-----------------------------------------------------------------------------------------------------------------------

@dataclass ( frozen = True )
class AppConfig:

    # Simulation parameters.

    scene:           str
    half_extent:     float
    variance:        float
    fps:             int
    frames:          int
    resolution_step: float | None
    isovalue:        float        = DEFAULT_ISOVALUE
    contour_backend: str          = DEFAULT_CONTOUR_BACKEND

    # Output parameters.

    movie_path: str | None = None
    offscreen:  bool       = False

    # Swarm style toggles (cinematic schedules these itself; defaults are harmless for cinematic).

    wireframe: bool = False
    oblique:   bool = False

    # Rendering parameters (the RenderConfig subset, folded in).

    grid_color:          RgbColor   = CINEMATIC_GRID_COLOR
    window_size:         WindowSize = DEFAULT_WINDOW_SIZE
    background_color:    str        = DEFAULT_BACKGROUND_COLOR
    projection:          str        = PROJECTION_PERSPECTIVE
    hidden_line_removal: bool       = DEFAULT_HIDDEN_LINE_REMOVAL

    #-------------------------------------------------------------------------------------------------------------------
    # Function: range
    #
    # Description:
    #
    #   Convenience alias for half_extent - the MATLAB scripts call the cube half-extent range.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   The cube half-extent (the MATLAB range).
    #-------------------------------------------------------------------------------------------------------------------

    @property
    def range ( self ) -> float:

        # Alias for half_extent - the MATLAB range (cube half-extent).

        # Return to caller.

        return self.half_extent

    #-------------------------------------------------------------------------------------------------------------------
    # Function: render_config
    #
    # Description:
    #
    #   Project this configuration onto the rendering-specific RenderConfig subset.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   A RenderConfig carrying this config's background colour, grid colour, window size, and projection - for code
    #   (e.g. the renderer) that only needs presentation.
    #-------------------------------------------------------------------------------------------------------------------

    def render_config ( self ) -> RenderConfig:

        # Build the rendering subset from the folded-in render fields.

        result = RenderConfig (
            background_color = self.background_color,
            grid_color       = self.grid_color,
            window_size      = self.window_size,
            projection       = self.projection,
        )

        # Return to caller.

        return result

    #-------------------------------------------------------------------------------------------------------------------
    # Function: for_scene
    #
    # Description:
    #
    #   Build an AppConfig populated with the authoritative defaults for a named scene. The defaults are reproduced
    #   verbatim from the MATLAB animation scripts: Gaussian3DAnimation.m for the cinematic scene and
    #   Gaussian3DTest01.m for the swarm.
    #
    # Arguments:
    #
    #   name : Scene name, 'cinematic' or 'swarm'.
    #
    # Returns:
    #
    #   A frozen AppConfig with that scene's defaults.
    #
    # Raises:
    #
    #   ValueError : If name is not a recognised scene.
    #-------------------------------------------------------------------------------------------------------------------

    @classmethod
    def for_scene ( cls, name: str ) -> "AppConfig":

        # Cinematic scene (Scene A) - port of Gaussian3DAnimation.m.

        if name == SCENE_CINEMATIC:

            result = cls (
                scene            = SCENE_CINEMATIC,
                half_extent      = CINEMATIC_RANGE,
                variance         = CINEMATIC_VARIANCE,
                isovalue         = DEFAULT_ISOVALUE,
                fps              = CINEMATIC_FPS,
                frames           = CINEMATIC_FRAMES,
                resolution_step  = CINEMATIC_RESOLUTION,
                contour_backend  = DEFAULT_CONTOUR_BACKEND,
                movie_path       = None,
                offscreen        = False,
                wireframe        = False,
                oblique          = False,
                grid_color       = CINEMATIC_GRID_COLOR,
                window_size      = DEFAULT_WINDOW_SIZE,
                background_color = DEFAULT_BACKGROUND_COLOR,
                projection       = CINEMATIC_PROJECTION,
            )

        # Swarm scene (Scene B) - port of Gaussian3DTest01.m.

        elif name == SCENE_SWARM:

            result = cls (
                scene            = SCENE_SWARM,
                half_extent      = SWARM_RANGE,
                variance         = SWARM_VARIANCE,
                isovalue         = DEFAULT_ISOVALUE,
                fps              = SWARM_FPS,
                frames           = SWARM_FRAMES,
                resolution_step  = SWARM_RESOLUTION,
                contour_backend  = DEFAULT_CONTOUR_BACKEND,
                movie_path       = None,
                offscreen        = False,
                wireframe        = False,
                oblique          = False,
                grid_color       = SWARM_GRID_COLOR,
                window_size      = DEFAULT_WINDOW_SIZE,
                background_color = DEFAULT_BACKGROUND_COLOR,
                projection       = SWARM_PROJECTION,
            )

        # Unknown scene - fail loudly with the list of valid names.

        else:

            valid_names = ", ".join ( ( SCENE_CINEMATIC, SCENE_SWARM ) )

            raise ValueError ( f"Unknown scene '{name}'. Valid scenes are: {valid_names}." )

        # Return to caller.

        return result

    #-------------------------------------------------------------------------------------------------------------------
    # Function: with_overrides
    #
    # Description:
    #
    #   Return a new AppConfig with the given fields overridden. Keys whose value is None are IGNORED rather than
    #   applied:
    #
    #   - This is deliberate: an unset CLI flag arrives as None and must NOT clobber a scene default.
    #   - A caller that genuinely wants to override a field always supplies a concrete value.
    #   - No field has None as a meaningful value that a CLI flag would set on purpose - e.g. movie_path = None is the
    #     no-recording default, and --record PATH only ever sets it to a real path - so ignoring None never loses
    #     information.
    #
    # Arguments:
    #
    #   **overrides : Field-name -> value pairs to apply. None values are skipped.
    #
    # Returns:
    #
    #   A new frozen AppConfig with the non-None overrides applied (the original is left unchanged, this dataclass being
    #   immutable).
    #
    # Raises:
    #
    #   TypeError : If an override names a field that does not exist on AppConfig.
    #-------------------------------------------------------------------------------------------------------------------

    def with_overrides ( self, **overrides: object ) -> "AppConfig":

        # Reject unknown keys up front so a typo'd override fails loudly instead of silently.

        valid_field_names = { field.name for field in fields ( self ) }

        for key in overrides:

            if key not in valid_field_names:

                valid_names = ", ".join ( sorted ( valid_field_names ) )

                raise TypeError ( f"Unknown configuration field '{key}'. Valid fields are: {valid_names}." )

        # Drop None values so unset CLI flags do not clobber scene defaults.

        applied_overrides = { key: value for key, value in overrides.items () if value is not None }

        # Build the new instance via dataclasses.replace (preserves immutability).

        result = replace ( self, **applied_overrides )

        # Return to caller.

        return result


# ---------------------------------------------------------------------------------------------------------------------
# Public surface.
# ---------------------------------------------------------------------------------------------------------------------

__all__ = [ "AppConfig", "RenderConfig" ]

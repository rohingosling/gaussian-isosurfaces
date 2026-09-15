#-----------------------------------------------------------------------------------------------------------------------
# Program: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   argparse front end and main () console entry point. What it does:
#
#   - Unifies the two MATLAB by-name entry points (Gaussian3DAnimation, Gaussian3DTest01) under one console script,
#     gaussian-isosurfaces, with a --scene selector.
#   - Builds an AppConfig, constructs the renderer + scene, runs the animation, and shuts down cleanly.
#   - The ConsoleMessage handshakes of the originals become ordinary CLI logging.
#
#   The merge (the heart of this module) is deliberately clobber-safe:
#
#   - Every flag that maps onto an AppConfig field defaults to None when unset - INCLUDING the boolean toggles, which
#     use action = 'store_true' with default = None (NOT the argparse default of False).
#   - This matters because AppConfig.with_overrides only DROPS None values; a False would be applied and would clobber
#     a scene default.
#   - So an unset flag arrives as None, is dropped, and the authoritative per-scene default from AppConfig.for_scene
#     stands.
#
# Usage:
#
#   gaussian-isosurfaces --scene cinematic
#   gaussian-isosurfaces --scene swarm --record
#   gaussian-isosurfaces --scene swarm --output particle_swarm.mp4
#-----------------------------------------------------------------------------------------------------------------------

import argparse
import logging

from .config   import AppConfig
from .renderer import IsosurfaceRenderer
from .scenes   import SCENES


#-----------------------------------------------------------------------------------------------------------------------
# Module constants.
#-----------------------------------------------------------------------------------------------------------------------

# Module-level logger; main () configures the handlers / level via logging.basicConfig.

logger = logging.getLogger ( "gaussian_isosurfaces" )

# Sentinel for "--record was given with NO path": resolve to the per-scene default filename in
# build_config. A bare object () is used (not a string) so it can never collide with a real path.

RECORD_DEFAULT = object ()

# Default movie filenames per scene, used when --record is given with no path.

DEFAULT_MOVIE_NAME = {
    "cinematic": "cinematic.mp4",
    "swarm": "particle_swarm.mp4",
}


#-----------------------------------------------------------------------------------------------------------------------
# Function: build_parser
#
# Description:
#
#   Construct the gaussian-isosurfaces CLI argument surface. Key conventions:
#
#   - Every flag that maps onto an AppConfig field defaults to None when unset, so the clobber-safe merge in
#     build_config leaves the per-scene default intact.
#   - The boolean toggles (--offscreen / --wireframe / --oblique) use action = 'store_true' with default = None, so an
#     unset toggle is None (dropped by the merge) rather than False (which would clobber a scene default).
#   - --isovalue and --backend also default to None (the per-scene defaults supply 0.5 / 'vtk').
#   - --record takes an OPTIONAL path (bare --record -> the RECORD_DEFAULT sentinel); --output always takes a path.
#     Precedence between the two is resolved in build_config.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   A fully configured argparse.ArgumentParser covering all CLI options.
#-----------------------------------------------------------------------------------------------------------------------

def build_parser () -> argparse.ArgumentParser:

    # Construct the gaussian-isosurfaces CLI argument surface.

    parser = argparse.ArgumentParser (
        prog        = "gaussian-isosurfaces",
        description = "Animated Gaussian-field metaball isosurfaces (PyVista / VTK).",
    )

    # Scene selector (required) and the scalar overrides (all default = None -> merge keeps the
    # per-scene default when the flag is omitted).

    parser.add_argument (
        "--scene",
        choices  = [ "cinematic", "swarm" ],
        required = True,
        help     = "Which animation to run."
    )

    parser.add_argument (
        "--frames",
        type    = int,
        default = None,
        help    = "Frame budget / stop condition (scene default if omitted)."
    )

    parser.add_argument (
        "--fps",
        type    = int,
        default = None,
        help    = "Animation and recording rate (scene default if omitted)."
    )

    parser.add_argument (
        "--resolution",
        type    = float,
        default = None,
        metavar = "STEP",
        help    = "Override the mesh step (scene default if omitted)."
    )

    parser.add_argument (
        "--isovalue",
        type    = float,
        default = None,
        help    = "Isosurface level (effective default: 0.5)."
    )

    parser.add_argument (
        "--backend",
        choices = [ "vtk", "skimage" ],
        default = None,
        help    = "Contour engine (effective default: vtk)."
    )

    parser.add_argument (
        "--window-size",
        type    = int,
        nargs   = 2,
        default = None,
        metavar = ( "W", "H" ),
        help    = "Interactive / render image size (scene default 1048 800 if omitted)."
    )

    # Recording: --record takes an OPTIONAL path (bare --record -> the per-scene default filename via
    # the RECORD_DEFAULT sentinel); --output always takes a path. Both set movie_path; precedence is
    # resolved in build_config (--output wins, then --record).

    parser.add_argument (
        "--record",
        nargs   = "?",
        const   = RECORD_DEFAULT,
        default = None,
        metavar = "PATH",
        help    = "Record an MP4. With no PATH, use the scene default filename (cinematic.mp4 / particle_swarm.mp4)."
    )

    parser.add_argument (
        "--output",
        default = None,
        metavar = "PATH",
        help    = "Record an MP4 to PATH (takes precedence over --record)."
    )

    # Boolean toggles: store_true with default = None so an unset toggle is None (dropped by the
    # merge), NOT False (which would clobber the scene default). This is the critical clobber-guard.

    parser.add_argument (
        "--offscreen",
        action  = "store_true",
        default = None,
        help    = "Headless render; the frame count is the authoritative stop."
    )

    parser.add_argument (
        "--wireframe",
        action  = "store_true",
        default = None,
        help    = "Swarm: white wireframe instead of blue Phong."
    )
    
    parser.add_argument (
        "--oblique",
        action  = "store_true",
        default = None,
        help    = "Swarm: view (45, 22.5) instead of (0, 0)."
    )

    # Hidden-line removal (the MATLAB 'hidden on/off') uses BooleanOptionalAction so it yields both
    # --hidden-lines (True) and --no-hidden-lines (False); default = None leaves an unset flag as None
    # (dropped by the merge), so the per-scene default of False stands.

    parser.add_argument (
        "--hidden-lines",
        action  = argparse.BooleanOptionalAction,
        default = None,
        help    = "Hidden-line removal (MATLAB hidden on/off): hide wireframe edges "
        "occluded by the surface. --no-hidden-lines forces it off (default)."
    )

    # Return data to caller.

    return parser


#-----------------------------------------------------------------------------------------------------------------------
# Function: build_config
#
# Description:
#
#   Resolve the parsed arguments into a single AppConfig via the clobber-safe merge:
#
#   - Start from the authoritative per-scene defaults (AppConfig.for_scene) and layer ONLY the explicitly-set flags on
#     top (with_overrides drops the None ones).
#   - The merge is AppConfig.for_scene ( args.scene ).with_overrides ( **flags ), where every flag is None when unset,
#     so with_overrides drops it and the authoritative per-scene default stands.
#   - scene is NOT passed to with_overrides (for_scene already set it).
#
#   movie_path is resolved first by this precedence:
#
#     1. args.output set                                            -> that path.
#     2. args.record is the bare sentinel (--record with no path)   -> DEFAULT_MOVIE_NAME[scene].
#     3. args.record is a path str                                  -> that path.
#     4. otherwise                                                  -> None (no recording).
#
# Arguments:
#
#   args : The argparse.Namespace returned by build_parser's parse_args.
#
# Returns:
#
#   The resolved config.AppConfig (per-scene defaults with the explicit flags applied).
#-----------------------------------------------------------------------------------------------------------------------

def build_config ( args: argparse.Namespace ) -> AppConfig:

    # Merge the parsed CLI arguments into an AppConfig (clobber-safe).

    # Resolve movie_path by precedence: --output wins, then a bare --record (sentinel -> per-scene
    # default filename), then an explicit --record PATH, else None (no recording).

    if args.output is not None:

        movie_path = args.output

    elif args.record is RECORD_DEFAULT:

        movie_path = DEFAULT_MOVIE_NAME [ args.scene ]

    elif args.record is not None:

        movie_path = args.record

    else:

        movie_path = None

    # A 2-int --window-size list becomes a (width, height) tuple; an omitted flag stays None.

    window_size = tuple ( args.window_size ) if args.window_size else None

    # Layer ONLY the explicitly-set flags onto the per-scene defaults. with_overrides drops the None
    # ones, so omitted flags (including the None-defaulted booleans) never clobber a scene default.
    # scene is NOT passed - for_scene already set it.

    config = AppConfig.for_scene ( args.scene ).with_overrides (
        frames              = args.frames,
        fps                 = args.fps,
        resolution_step     = args.resolution,
        isovalue            = args.isovalue,
        contour_backend     = args.backend,
        movie_path          = movie_path,
        offscreen           = args.offscreen,
        wireframe           = args.wireframe,
        oblique             = args.oblique,
        window_size         = window_size,
        hidden_line_removal = args.hidden_lines,
    )

    # Return data to caller.

    return config


#-----------------------------------------------------------------------------------------------------------------------
# Function: run_scene
#
# Description:
#
#   Construct the renderer + scene from a resolved AppConfig, run the animation loop, and report start / completion via
#   logging (the ConsoleMessage handshakes of the originals). Steps:
#
#   - Construct an IsosurfaceRenderer.
#   - Look up the scene class in SCENES by config.scene and construct it as SceneClass ( renderer, config ).
#   - Drive scene.run (), which returns the number of frames rendered; the renderer honours config.offscreen /
#     window_size / fps / movie_path through the scene loop.
#   - Emit a concise start line and a completion line via logger (replacing the MATLAB ConsoleMessage prints).
#
# Arguments:
#
#   config : The resolved config.AppConfig (the single source of truth for the run).
#
# Returns:
#
#   Process exit code (0 on success).
#-----------------------------------------------------------------------------------------------------------------------

def run_scene ( config: AppConfig ) -> int:

    # Build the renderer + scene from config and run the animation loop.

    # Build the renderer (VTK state is created lazily in renderer.start (), driven by the scene loop).

    renderer = IsosurfaceRenderer ( config )

    # Look up the scene class by name and construct it with the injected renderer + config.

    scene_class = SCENES [ config.scene ]
    scene       = scene_class ( renderer, config )

    # Log a concise start line (the ConsoleMessage handshake of the originals).

    logger.info (
        "Running scene '%s': frames=%d, fps=%d, offscreen=%s, movie_path=%s",
        config.scene,
        config.frames,
        config.fps,
        config.offscreen,
        config.movie_path,
    )

    # Drive the animation loop; run () returns the number of frames actually rendered.

    frames_rendered = scene.run ()

    # Log completion, naming the output file when recording.

    if config.movie_path:

        logger.info (
            "Scene '%s' complete: %d frame(s) rendered -> %s",
            config.scene,
            frames_rendered,
            config.movie_path,
        )

    else:

        logger.info (
            "Scene '%s' complete: %d frame(s) rendered (no recording).",
            config.scene,
            frames_rendered,
        )

    # Return success to caller.

    return 0


#-----------------------------------------------------------------------------------------------------------------------
# Function: main
#
# Description:
#
#   Console entry point for the gaussian-isosurfaces script. Parses the arguments, configures logging at INFO, merges
#   the arguments into an AppConfig (build_config), and dispatches to run_scene, returning its exit code.
#
# Arguments:
#
#   argv : Optional argument vector (defaults to sys.argv[1:] when None).
#
# Returns:
#
#   Process exit code (0 on success).
#-----------------------------------------------------------------------------------------------------------------------

def main ( argv = None ) -> int:

    # Parse arguments, build the configuration, and run the selected scene.

    parser = build_parser ()
    args   = parser.parse_args ( argv )

    # Configure logging once at INFO (the ConsoleMessage handshakes of the originals become logging).

    logging.basicConfig ( level = logging.INFO, format = "%(levelname)s %(name)s: %(message)s" )

    # Merge the parsed arguments into the single AppConfig, then run the scene.

    config = build_config ( args )

    # Return to caller.

    return run_scene ( config )


if __name__ == "__main__":

    raise SystemExit ( main () )

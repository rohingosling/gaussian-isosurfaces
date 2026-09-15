#-----------------------------------------------------------------------------------------------------------------------
# Module:  renderer.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   The sole owner of VTK / PyVista state (IsosurfaceRenderer). A thin wrapper over ``pyvista.Plotter`` that owns:
#
#   - The window / offscreen surface and the single metaball actor.
#   - Lighting: a camera-following headlight as the MATLAB ``camlight`` equivalent.
#   - Camera: the azimuth / elevation mapping for ``view(0,0)`` and ``view(45,22.5)``.
#   - Axes / grid: green per scene, black background, equal aspect, fixed bounds, axis-off.
#   - Projection: parallel for the swarm scene.
#   - The movie writer and the ESC stop callback.
#
#   Scenes never touch a Plotter directly - they hand the renderer a freshly contoured ``PolyData`` plus a
#   ``StyleState``.
#
#   Public surface:
#   - ``IsosurfaceRenderer(config)`` with ``start``, ``set_mesh``, ``set_camera``, ``set_axes``, ``open_movie``,
#     ``write_frame``, ``render``, ``show_interactive``, ``on_key``, ``requested_stop``, ``close``.
#   - ``matlab_view_vectors(azimuth_deg, elevation_deg)`` - the pure (NO GL) ``view(az,el)`` -> (direction, up) trig
#     mapping, also exposed as ``IsosurfaceRenderer.matlab_view_vectors``.
#
#   The MATLAB ``view(az, el)`` -> camera mapping:
#   The MATLAB zero orientation looks along +y (the camera sits on the -y side looking toward +y). ``az`` is azimuth in
#   degrees, a rotation about +z, counter-clockwise positive; ``el`` is elevation in degrees above the xy-plane. With
#   az / el in radians:
#
#       p (target -> camera)        = ( sin(az)*cos(el), -cos(az)*cos(el), sin(el) )
#       view_direction (cam -> tgt) = -p = ( -sin(az)*cos(el), cos(az)*cos(el), -sin(el) )
#       up                          = ( -sin(az)*sin(el),  cos(az)*sin(el),  cos(el) )
#
#   Notes on the mapping:
#
#   - Anchors: view(0,0) -> direction (0, +1, 0), up (0, 0, 1); view(90,0) -> direction (-1, 0, 0); view(0,90) ->
#     looking down, up (0, 1, 0).
#   - The grids are symmetric cubes centred at the origin, so the focal point is always (0, 0, 0) and the camera
#     position is ``focal + distance * p``.
#   - PyVista's ``camera.direction`` is the viewing direction (camera -> focal), i.e. ``-p`` exactly, so it equals
#     ``view_direction``.
#   - Framing / distance is out of scope for correctness: only direction and up are asserted, and framing is LOCKED to
#     the fixed cube bounds so the moving metaballs never auto-zoom frame to frame.
#-----------------------------------------------------------------------------------------------------------------------

import numpy as np
import pyvista as pv

from .config import PROJECTION_ORTHOGRAPHIC


#-----------------------------------------------------------------------------------------------------------------------
# Module constants.
#-----------------------------------------------------------------------------------------------------------------------

# The single metaball actor is always added / replaced under this constant name, so each frame's mesh
# REPLACES the previous one instead of accumulating actors in the renderer.

METABALL_ACTOR_NAME = "metaball"

# White wireframe edge colour (MATLAB FaceColor 'none' + white edge). The face / edge / lighting
# choice itself comes from the per-frame StyleState; this is just the fixed edge colour.

WIREFRAME_EDGE_COLOR = "white"

# A sensible positive camera distance for placing ``position = focal + distance * p``. The exact
# value is irrelevant: ``reset_camera ( bounds = fixed_bounds )`` reframes to the fixed cube
# afterwards, preserving only the direction / up the placement established.

DEFAULT_CAMERA_DISTANCE = 10.0


#-----------------------------------------------------------------------------------------------------------------------
# Function: matlab_view_vectors
#
# Description:
#
#   The pure (NO Plotter / NO GL) MATLAB ``view(az, el)`` -> (direction, up) trig mapping:
#
#   - Computes the unit viewing direction (camera -> target) and the unit camera up vector from the azimuth /
#     elevation in degrees, by pure trig with no GL, so it is unit-testable without an OpenGL context.
#   - ``set_camera`` MUST use this so the renderer and the tests share one source of truth.
#
#   With az / el in radians and ``p = ( sin(az)*cos(el), -cos(az)*cos(el), sin(el) )`` the target -> camera vector, the
#   viewing direction (camera -> target) is ``-p`` and the camera up is
#   ``( -sin(az)*sin(el), cos(az)*sin(el), cos(el) )``. Both returned vectors are unit length by construction. The
#   anchors hold exactly: view(0,0) -> direction (0, +1, 0), up (0, 0, 1); view(90,0) -> direction (-1, 0, 0);
#   view(0,90) -> up (0, 1, 0).
#
# Arguments:
#
#   azimuth_deg   : Azimuth in degrees (rotation about +z, counter-clockwise positive).
#   elevation_deg : Elevation in degrees above the xy-plane.
#
# Returns:
#
#   ( direction, up ) : two unit numpy float64 arrays of shape (3,). ``direction`` is the viewing direction
#   (camera -> target), equal to PyVista's ``camera.direction``; ``up`` is the camera up.
#-----------------------------------------------------------------------------------------------------------------------

def matlab_view_vectors ( azimuth_deg, elevation_deg ):

    # Map a MATLAB view(az, el) to the (direction, up) camera vectors by pure trig (no GL).

    # Convert to radians once.

    azimuth   = np.radians ( float ( azimuth_deg ) )
    elevation = np.radians ( float ( elevation_deg ) )

    sin_azimuth   = np.sin ( azimuth )
    cos_azimuth   = np.cos ( azimuth )
    sin_elevation = np.sin ( elevation )
    cos_elevation = np.cos ( elevation )

    # p is the target -> camera vector; the viewing direction (camera -> target) is its negation.

    target_to_camera = np.array (
        [
            sin_azimuth * cos_elevation,
            -cos_azimuth * cos_elevation,
            sin_elevation,
        ],
        dtype = np.float64,
    )

    view_direction = -target_to_camera

    # Camera up vector.

    up = np.array (
        [
            -sin_azimuth * sin_elevation,
            cos_azimuth * sin_elevation,
            cos_elevation,
        ],
        dtype = np.float64,
    )

    # Return the (direction, up) pair to the caller.

    return view_direction, up


#-----------------------------------------------------------------------------------------------------------------------
# Class: IsosurfaceRenderer
#
# Description:
#
#   The sole owner of PyVista / VTK rendering state for one animated metaball scene. Wraps a single
#   ``pyvista.Plotter`` and exposes a small, frame-oriented API the scene layer drives:
#
#   - ``start`` - build the Plotter, headlight, projection, and ESC wiring.
#   - ``set_mesh`` - replace the one metaball actor under a constant name, applying a per-frame
#     :class:`style.StyleState`.
#   - ``set_camera`` - apply the MATLAB ``view(az, el)`` mapping with framing locked to the fixed cube.
#   - ``set_axes`` - grid / bounds visibility and per-scene colour over the fixed cube.
#   - ``open_movie`` / ``write_frame`` - streamed MP4 recording.
#   - ``render`` - refresh the current frame.
#   - ``show_interactive`` - open the live window.
#
#   ESC or a window close sets :attr:`requested_stop`.
#
#   The renderer NEVER imports the scenes package - scenes import the renderer, hand it a freshly contoured
#   ``pyvista.PolyData`` plus a ``StyleState``, and let it own all VTK state. Pixel-exactness is explicitly NOT a goal;
#   only structure (camera vectors, non-blank output, file produced) is contractual.
#
# Attributes:
#
#   config        : The :class:`config.AppConfig` (single source of truth).
#   render_config : The :class:`config.RenderConfig` presentation subset of ``config``.
#   fixed_bounds  : The constant cube bounds ``(-r,-r,-r, +r,+r,+r)`` from ``config.half_extent`` - the framing the
#                   camera is locked to so metaballs never auto-zoom.
#   focal_point   : The fixed camera focal point ``(0, 0, 0)`` (the grids are origin-centred cubes).
#   plotter       : The ``pyvista.Plotter`` (None until :meth:`start`).
#-----------------------------------------------------------------------------------------------------------------------

class IsosurfaceRenderer:

    # ------------------------------------------------------------------------------------------------
    # The pure view mapping is exposed as a staticmethod too, so callers / tests can reach it as
    # ``IsosurfaceRenderer.matlab_view_vectors`` as well as the module-level function.
    # ------------------------------------------------------------------------------------------------

    matlab_view_vectors = staticmethod ( matlab_view_vectors )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: __init__
    #
    # Description:
    #
    #   Store the configuration and precompute the fixed cube bounds; do NOT create the Plotter yet. Plotter creation
    #   is deferred to :meth:`start` so that constructing a renderer is cheap and side-effect-free (no OpenGL context
    #   until the scene is actually about to run).
    #
    # Arguments:
    #
    #   config : The :class:`config.AppConfig` single source of truth (carries half_extent, fps, offscreen,
    #            window_size, grid_color, background_color, projection, ...).
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def __init__ ( self, config ):

        # Store the configuration and precompute the fixed cube bounds; do NOT create the Plotter yet.

        self.config        = config
        self.render_config = config.render_config ()

        # Fixed cube bounds from the half-extent: the camera is framed to THESE every frame, so the
        # moving metaballs never trigger an auto-zoom. The cubes are origin-centred, so the focal
        # point is fixed at the origin.

        half_extent = float ( config.half_extent )

        self.fixed_bounds = (
            -half_extent, half_extent,
            -half_extent, half_extent,
            -half_extent, half_extent,
        )

        self.focal_point = ( 0.0, 0.0, 0.0 )

        # Lazily-created PyVista state.

        self.plotter    = None
        self._headlight = None
        self._actor     = None
        self._started   = False

        # Last-applied scheduled camera view and axis / grid visibility. The scene loop calls
        # set_camera / set_axes EVERY frame, but they only (re)apply when the SCHEDULE actually changes, because:
        #
        #   - Re-applying the camera every frame would reset it each frame and fight interactive mouse rotation (the
        #     live window would keep snapping back).
        #   - Rebuilding the bounds actor every frame makes the grid flicker.
        #
        # None forces the first frame after start () to apply.

        self._applied_view = None
        self._applied_axes = None

        # ESC / window-close stop flag (interactive only - offscreen has no key events, so the frame
        # budget owned by the scene layer is the authoritative stop).

        self._requested_stop = False

    #-------------------------------------------------------------------------------------------------------------------
    # Function: requested_stop
    #
    # Description:
    #
    #   Whether a stop has been requested (ESC pressed or the window closed). Initially False. Offscreen mode never
    #   fires key events, so this stays False there and the scene layer's frame budget is the authoritative stop.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   True once ESC / window-close has fired, False otherwise.
    #-------------------------------------------------------------------------------------------------------------------

    @property
    def requested_stop ( self ):

        # Whether a stop has been requested (ESC pressed or the window closed).

        # Return to caller.

        return self._requested_stop

    #-------------------------------------------------------------------------------------------------------------------
    # Function: on_key
    #
    # Description:
    #
    #   Stop callback wired to the ESC key-event (and reusable for a window-close handler). Sets the internal stop flag
    #   so the next :attr:`requested_stop` poll returns True. Offscreen plotters never deliver key events, so this only
    #   ever fires in interactive mode.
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

        # Stop callback wired to the ESC key-event (and reusable for a window-close handler).

        # Raise the stop flag; the scene loop polls requested_stop between frames.

        self._requested_stop = True

    #-------------------------------------------------------------------------------------------------------------------
    # Function: start
    #
    # Description:
    #
    #   Create the Plotter and establish the persistent render state: black background, ONE camera-following headlight
    #   (the camlight equivalent, added once - never per frame), the projection mode from config, and the ESC key-event
    #   wired to the stop flag. Idempotent: a second call is a no-op so the scene layer can call it defensively.
    #
    #   Concretely, this:
    #
    #   - Creates ``pyvista.Plotter ( off_screen = config.offscreen, window_size = config.window_size )`` and sets the
    #     black background.
    #   - Adds exactly ONE ``pyvista.Light ( light_type = 'headlight' )`` (the ``camlight`` equivalent) - added once so
    #     it never accumulates; per-frame unlit bands disable lighting on the ACTOR, not by removing the light.
    #   - Selects the camera projection from ``config.projection`` (orthographic -> ``enable_parallel_projection``).
    #   - Applies hidden-line removal from ``config.hidden_line_removal`` (the MATLAB ``hidden on/off``; a one-time
    #     per-Plotter setting).
    #   - Registers the ESC key-event onto :meth:`on_key`.
    #
    #   Safe to call more than once (idempotent).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   self, so callers can chain ``renderer.start ().set_mesh ( ... )``.
    #-------------------------------------------------------------------------------------------------------------------

    def start ( self ):

        # Build the Plotter and its persistent state (background, headlight, projection, ESC wiring).

        # Idempotent: a second start does nothing (the scene layer may call it defensively).

        if self._started:

            return self

        # Create the Plotter on the configured surface (offscreen for headless / recording).
        # lighting = 'none' suppresses PyVista's default 5-light "light kit" (1 headlight + 4 camera
        # lights); the scene is then lit by the SINGLE headlight added below, matching MATLAB's lone
        # camlight. Without this the renderer would carry 6 lights, not one.

        self.plotter = pv.Plotter (
            off_screen  = bool ( self.config.offscreen ),
            window_size = list ( self.config.window_size ),
            lighting    = "none",
        )

        # Black figure / axes background.

        self.plotter.set_background ( self.render_config.background_color )

        # ONE camera-following headlight, added once (the MATLAB camlight equivalent).
        # Never re-added per frame; unlit bands toggle lighting on the actor, not this light.

        self._headlight = pv.Light ( light_type = "headlight" )
        self.plotter.add_light ( self._headlight )

        # Camera projection from config: orthographic (swarm) -> parallel projection; perspective
        # (cinematic) -> the default perspective.

        self._apply_projection ( self.config.projection )

        # Hidden-line removal (the MATLAB 'hidden on/off'): a one-time per-Plotter setting (NOT
        # per-frame). ON hides wireframe edges occluded by the surface; OFF (the default) keeps the
        # see-through wireframe look. Solid Phong surfaces are depth-tested regardless, so this is
        # mainly a wireframe concern.

        if self.config.hidden_line_removal:

            self.plotter.enable_hidden_line_removal ()

        else:

            self.plotter.disable_hidden_line_removal ()

        # Wire ESC to the stop flag. Registering the key-event is harmless offscreen (it never fires).

        self.plotter.add_key_event ( "Escape", self.on_key )

        # A fresh Plotter: force the first set_camera / set_axes call to apply.

        self._applied_view = None
        self._applied_axes = None

        self._started = True

        # Return to caller.

        return self

    #-------------------------------------------------------------------------------------------------------------------
    # Function: _apply_projection
    #
    # Description:
    #
    #   Apply a camera projection mode to the Plotter (internal).
    #
    # Arguments:
    #
    #   projection : ``'orthographic'`` -> ``enable_parallel_projection``; anything else (``'perspective'``) ->
    #                ``disable_parallel_projection``.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def _apply_projection ( self, projection ):

        # Apply a camera projection mode to the Plotter.

        # Swarm uses orthographic (parallel) projection; cinematic uses the default perspective.

        if projection == PROJECTION_ORTHOGRAPHIC:

            self.plotter.enable_parallel_projection ()

        else:

            self.plotter.disable_parallel_projection ()

    #-------------------------------------------------------------------------------------------------------------------
    # Function: set_mesh
    #
    # Description:
    #
    #   (Re)place the single metaball actor under the constant METABALL_ACTOR_NAME, applying the per-frame StyleState.
    #   Because the actor name is constant, each call REPLACES the previous mesh rather than accumulating actors. The
    #   styling rules are:
    #
    #   - Wireframe bands render ``style = 'wireframe'`` with a white edge colour and no face colour.
    #   - Solid bands render ``style = 'surface'`` with ``color = style.face_color`` and ``smooth_shading = True``
    #     (Phong).
    #   - The actor's lighting follows ``style.lighting`` (``lighting = False`` for the unlit bands); only the actor's
    #     lighting is disabled, while the headlight added in :meth:`start` always remains.
    #
    # Arguments:
    #
    #   mesh  : The freshly contoured ``pyvista.PolyData`` metaball surface for this frame.
    #   style : The resolved :class:`style.StyleState` (wireframe / face_color / lighting / ...).
    #
    # Returns:
    #
    #   The created actor (also retained on ``self._actor``).
    #
    # Raises:
    #
    #   RuntimeError : If called before :meth:`start` (the Plotter does not yet exist).
    #-------------------------------------------------------------------------------------------------------------------

    def set_mesh ( self, mesh, style ):

        # Replace the single metaball actor with mesh, styled by the per-frame style.

        self._require_started ( "set_mesh" )

        # Wireframe vs solid face: select the PyVista add_mesh keywords from the StyleState. The
        # constant name= guarantees replacement, not accumulation.

        if style.wireframe:

            # Wireframe: white edges, no face colour, lighting off for the unlit bands.

            self._actor = self.plotter.add_mesh (
                mesh,
                name         = METABALL_ACTOR_NAME,
                style        = "wireframe",
                color        = WIREFRAME_EDGE_COLOR,
                lighting     = bool ( style.lighting ),
                reset_camera = False,
            )

        else:

            # Solid surface: the StyleState face colour, Phong (smooth) shading, lighting per style.

            self._actor = self.plotter.add_mesh (
                mesh,
                name           = METABALL_ACTOR_NAME,
                style          = "surface",
                color          = style.face_color,
                smooth_shading = True,
                lighting       = bool ( style.lighting ),
                reset_camera   = False,
            )

        # Return the actor to the caller.

        return self._actor

    #-------------------------------------------------------------------------------------------------------------------
    # Function: set_camera
    #
    # Description:
    #
    #   Apply the MATLAB view(az, el) mapping and LOCK the framing to the fixed cube. Step by step, this:
    #
    #   - Computes the (direction, up) via :func:`matlab_view_vectors`.
    #   - Sets ``focal_point = (0,0,0)``, ``position = focal + DEFAULT_CAMERA_DISTANCE * p`` (where ``p = -direction``),
    #     and ``camera.up = up``.
    #   - Calls ``reset_camera ( bounds = self.fixed_bounds )``, which reframes to the constant cube while PRESERVING
    #     the direction / up, so framing is identical across frames / scales.
    #   - Sets ``plotter.camera_set = True`` so a subsequent :meth:`set_mesh` (add_mesh) never auto-resets / auto-zooms
    #     the view.
    #
    #   After this call ``plotter.camera.direction == view_direction`` and ``plotter.camera.up == up`` exactly;
    #   distance / framing is out of scope for correctness.
    #
    # Arguments:
    #
    #   view : A ``( azimuth_deg, elevation_deg )`` tuple (e.g. ``style.view``).
    #
    # Returns:
    #
    #   None.
    #
    # Raises:
    #
    #   RuntimeError : If called before :meth:`start`.
    #-------------------------------------------------------------------------------------------------------------------

    def set_camera ( self, view ):

        # Apply a MATLAB view(az, el) and lock framing to the fixed cube (no auto-zoom).

        self._require_started ( "set_camera" )

        azimuth_deg, elevation_deg = view

        # Only (re)apply the camera when the SCHEDULED view changes. The scene loop calls this every
        # frame, but within a keyframe band the view is constant - re-applying it every frame would
        # reset the camera each frame and fight interactive mouse rotation (the live window would keep
        # snapping back to the scheduled angle). A no-op when unchanged lets the user orbit freely; the
        # camera snaps to the scheduled view only when the band's view actually changes.

        view_key = ( float ( azimuth_deg ), float ( elevation_deg ) )

        if view_key == self._applied_view:

            return

        self._applied_view = view_key

        # Pure trig mapping (no GL) - the single source of truth for the view vectors.

        view_direction, up = matlab_view_vectors ( azimuth_deg, elevation_deg )

        # p (target -> camera) is the negation of the viewing direction; the camera sits at
        # focal + distance * p. The distance is arbitrary - reset_camera reframes to the fixed cube.

        target_to_camera = -view_direction
        position         = np.asarray ( self.focal_point, dtype = np.float64 ) + DEFAULT_CAMERA_DISTANCE * target_to_camera

        camera = self.plotter.camera

        camera.focal_point = tuple ( float ( v ) for v in self.focal_point )
        camera.position    = tuple ( float ( v ) for v in position )
        camera.up          = tuple ( float ( v ) for v in up )

        # Lock framing to the FIXED cube bounds: reset_camera fits these bounds while preserving the
        # direction / up just set, so framing is constant across frames regardless of metaball scale.

        self.plotter.reset_camera ( bounds = self.fixed_bounds )

        # Mark the camera as user-set so a later add_mesh does not auto-reset / auto-zoom the view.

        self.plotter.camera_set = True

    #-------------------------------------------------------------------------------------------------------------------
    # Function: set_axes
    #
    # Description:
    #
    #   Apply grid / axis visibility and the per-scene grid colour over the FIXED cube bounds:
    #
    #   - When ``style.axis`` (or ``style.grid``) is True, draw the bounds / grid actor over ``self.fixed_bounds`` in
    #     ``config.grid_color`` (cinematic ``(0, 0.75, 0)``; swarm ``(0, 0.5, 0)``).
    #   - When ``style.axis`` is False, remove the bounds actor (the MATLAB ``axis off`` of the final cinematic band).
    #
    #   The bounds are always the fixed cube, so the grid never rescales as the metaballs move.
    #
    # Arguments:
    #
    #   style : The resolved :class:`style.StyleState` (its ``axis`` / ``grid`` flags drive visibility).
    #
    # Returns:
    #
    #   None.
    #
    # Raises:
    #
    #   RuntimeError : If called before :meth:`start`.
    #-------------------------------------------------------------------------------------------------------------------

    def set_axes ( self, style ):

        # Show / hide the grid + bounds over the fixed cube, coloured per scene.

        self._require_started ( "set_axes" )

        # Only (re)apply the grid / bounds when the axis|grid visibility changes. The scene loop calls
        # this every frame, but rebuilding the bounds actor every frame (remove + show) makes the grid
        # visibly flicker; within a band the visibility is constant, so rebuild it only on a change.

        axes_key = ( bool ( style.axis ), bool ( style.grid ) )

        if axes_key == self._applied_axes:

            return

        self._applied_axes = axes_key

        # Remove any previous bounds actor first, so toggling axis off truly hides the grid and
        # toggling it back on re-creates it cleanly (no stale / duplicate bounds actor).

        self.plotter.remove_bounds_axes ()

        # 'axis off' -> nothing more to draw.

        if not ( style.axis or style.grid ):

            return

        # Draw the grid / bounds over the FIXED cube in the per-scene grid colour. show_grid gives the
        # graph-style grid lines (MATLAB 'grid on'); locking bounds= to the fixed cube keeps it from
        # rescaling frame to frame.

        self.plotter.show_grid (
            bounds = self.fixed_bounds,
            color  = self.render_config.grid_color,
        )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: open_movie
    #
    # Description:
    #
    #   Open a streamed MP4 movie writer at ``config.fps`` (call BEFORE the first frame). Delegates to
    #   ``plotter.open_movie ( path, framerate = config.fps )``. Frames are then streamed via :meth:`write_frame` (no
    #   in-RAM frame buffer); encoding is H.264 through the bundled imageio-ffmpeg.
    #
    # Arguments:
    #
    #   path : Output MP4 path.
    #
    # Returns:
    #
    #   None.
    #
    # Raises:
    #
    #   RuntimeError : If called before :meth:`start`.
    #-------------------------------------------------------------------------------------------------------------------

    def open_movie ( self, path ):

        # Open a streamed MP4 movie writer at config.fps (call BEFORE the first frame).

        self._require_started ( "open_movie" )

        # Open the streamed writer at the configured frame rate (must precede the first write_frame).

        self.plotter.open_movie ( path, framerate = self.config.fps )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: write_frame
    #
    # Description:
    #
    #   Append the current frame to the open movie (streamed, no RAM buffer). Delegates to ``plotter.write_frame ()``;
    #   requires a prior :meth:`open_movie`.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #
    # Raises:
    #
    #   RuntimeError : If called before :meth:`start`.
    #-------------------------------------------------------------------------------------------------------------------

    def write_frame ( self ):

        # Append the current frame to the open movie (streamed, no RAM buffer).

        self._require_started ( "write_frame" )

        # Stream one frame to the open movie writer.

        self.plotter.write_frame ()

    #-------------------------------------------------------------------------------------------------------------------
    # Function: render
    #
    # Description:
    #
    #   Composite / refresh the current frame so the next screenshot / write_frame captures the latest state:
    #
    #   - Offscreen mode does a plain ``plotter.render ()``, enough to update the back buffer.
    #   - Interactive mode calls ``plotter.update ()`` to pump the live window (so it reflects the new mesh / camera /
    #     axes), falling back to ``render`` if the window is not yet shown.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #
    # Raises:
    #
    #   RuntimeError : If called before :meth:`start`.
    #-------------------------------------------------------------------------------------------------------------------

    def render ( self ):

        # Refresh the current frame so the next screenshot / write_frame captures the latest state.

        self._require_started ( "render" )

        # Offscreen: a plain render is enough to update the back buffer for screenshot / write_frame.

        if self.config.offscreen:

            self.plotter.render ()

            return

        # Interactive: pump the live window if it is up, else fall back to a plain render.

        update = getattr ( self.plotter, "update", None )

        if callable ( update ):

            update ()

        else:

            self.plotter.render ()

    #-------------------------------------------------------------------------------------------------------------------
    # Function: show_interactive
    #
    # Description:
    #
    #   Open the live interactive window WITHOUT blocking (the scene loop owns the frame cadence). Uses
    #   show(interactive_update=True, auto_close=False) so control returns immediately and the loop can call
    #   render()/write_frame() per frame. ESC / window-close set requested_stop. A no-op in offscreen mode.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #
    # Raises:
    #
    #   RuntimeError : If called before :meth:`start`.
    #-------------------------------------------------------------------------------------------------------------------

    def show_interactive ( self ):

        # Open the interactive window non-blocking so the scene loop can drive per-frame updates.

        self._require_started ( "show_interactive" )

        # Offscreen has no interactive window - nothing to open.

        if self.config.offscreen:

            return

        # Non-blocking show: return immediately so the scene loop owns the frame cadence.

        self.plotter.show ( interactive_update = True, auto_close = False )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: close
    #
    # Description:
    #
    #   Close the Plotter and release the renderer's VTK state. Closes the movie writer (if open) and the Plotter, then
    #   drops the actor / headlight / Plotter handles. Safe to call more than once. Leaves :attr:`requested_stop`
    #   intact for a final poll.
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

        # Close the Plotter and release the renderer's VTK state.

        # Close the Plotter (which also finalises any open movie writer), then drop the handles.

        if self.plotter is not None:

            self.plotter.close ()

        self.plotter    = None
        self._actor     = None
        self._headlight = None
        self._started   = False

    #-------------------------------------------------------------------------------------------------------------------
    # Function: _require_started
    #
    # Description:
    #
    #   Guard that :meth:`start` has been called before a Plotter-dependent operation (internal).
    #
    # Arguments:
    #
    #   operation : The method name, used in the error message.
    #
    # Returns:
    #
    #   None.
    #
    # Raises:
    #
    #   RuntimeError : If the Plotter has not been created yet.
    #-------------------------------------------------------------------------------------------------------------------

    def _require_started ( self, operation ):

        # Guard that start () has been called before a Plotter-dependent operation.

        # Fail loudly with the offending operation if the Plotter is not up yet.

        if self.plotter is None:

            raise RuntimeError ( f"IsosurfaceRenderer.{operation} () called before start ()." )


#-----------------------------------------------------------------------------------------------------------------------
# Public surface.
#-----------------------------------------------------------------------------------------------------------------------

__all__ = [ "IsosurfaceRenderer", "matlab_view_vectors" ]

#-----------------------------------------------------------------------------------------------------------------------
# Module:  base.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Abstract per-frame animation driver (BaseScene) - the shared `while loop == true` body of both MATLAB scripts. It
#   owns:
#
#   - The frame loop, time advancement, and field / isosurface / renderer wiring.
#   - The stop conditions (ESC, window-closed, frame-count) and frame recording.
#
#   A concrete scene supplies only the frame-dependent inputs through five abstract hooks (centers, style, variance,
#   resolution_step, advance_time).
#
#   A load-bearing ordering rule: the time / angle accumulator is advanced ONLY AFTER the per-frame field is built, so
#   frame N's surface uses the pre-increment parameter and the increment shows up only on frame N+1 (the same
#   advance-after-build ordering the cinematic scene relies on).
#
#   Public surface: BaseScene ( renderer, config ) (ABC) with run (); abstract centers ( frame ), style ( frame ),
#   variance ( frame ), resolution_step ( frame ), advance_time ().
#
#   The constructor takes ( renderer, config ), not a pre-built field; BaseScene builds the field itself, because:
#
#   - The cinematic scene REBUILDS the field mid-run whenever its per-band resolution step changes (a coarser / finer
#     grid is a differently shaped volume with a different SampleGrid), so one fixed injected field cannot serve every
#     frame.
#   - BaseScene therefore builds the field lazily from config.half_extent + the per-frame resolution_step ( frame )
#     hook, rebuilding the SampleGrid + GaussianField only when the step changes and reusing the exact same objects
#     otherwise (so grid identity is preserved across constant-step frames).
#   - The renderer is still injected, so the frame loop stays testable with a GL-free stub renderer.
#-----------------------------------------------------------------------------------------------------------------------

import abc
import time

from ..field      import SampleGrid, GaussianField
from ..isosurface import extract_isosurface


#-----------------------------------------------------------------------------------------------------------------------
# Class: BaseScene
#
# Description:
#
#   Abstract per-frame animation driver shared by both concrete scenes. Owns the common frame loop (the body of both
#   MATLAB `while` scripts):
#
#   - For each 1-based frame it obtains the field for the frame's resolution step (rebuilding the grid only when the
#     step changes), sums the per-frame Gaussian centres into a volume, contours that volume into a mesh, hands the
#     mesh + per-frame style to the injected renderer, optionally records the frame, and only THEN advances the
#     subclass's time / angle accumulator (the load-bearing advance-after-field ordering).
#   - Stops when the frame budget config.frames is exhausted or the renderer signals IsosurfaceRenderer.requested_stop
#     (ESC / window-close). Offscreen mode never fires key events, so there the frame budget is authoritative.
#
#   Subclasses override only the five abstract hooks - centers, style, variance, resolution_step, and advance_time - so
#   the divergence between the two animations is fully captured there; everything below the scene layer (field,
#   isosurface, renderer, loop) is shared.
#
#   The constructor takes ( renderer, config ), not a pre-built field: the field is built internally and rebuilt when
#   the resolution step changes, because a fixed injected field cannot follow the cinematic scene's mid-run resolution
#   changes. The renderer is injected so the loop stays testable with a GL-free stub.
#
# Attributes:
#
#   renderer       : The injected renderer (an IsosurfaceRenderer, or a GL-free stub in tests) that owns all VTK /
#                    PyVista state; the loop drives it per frame.
#   config         : The AppConfig single source of truth (half_extent, frames, isovalue, contour_backend, movie_path,
#                    offscreen, fps, ...).
#   half_extent    : Cached cube half-extent r from config.half_extent; the grid spans [ -r, +r ] on every axis.
#   _current_step  : The resolution step of the cached field, or None until the first build (so frame 1 always builds).
#   _current_field : The cached GaussianField, reused across constant-step frames so grid identity is preserved (None
#                    until the first build).
#
#-----------------------------------------------------------------------------------------------------------------------

class BaseScene ( abc.ABC ):

    #-------------------------------------------------------------------------------------------------------------------
    # Function: __init__
    #
    # Description:
    #
    #   Store the injected renderer + config and initialise the (lazy) grid / field cache. No field is built here: the
    #   first _field_for_step call (on frame 1) builds it, because the cached step starts as None so the first frame's
    #   step always differs and forces a build.
    #
    # Arguments:
    #
    #   renderer : The renderer to drive (an IsosurfaceRenderer or a GL-free stub exposing the same per-frame +
    #              lifecycle methods). Injected so the loop is testable.
    #   config   : The AppConfig single source of truth.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def __init__ ( self, renderer, config ):

        # Store the injected renderer + config and initialise the lazy grid / field cache.

        self.renderer = renderer
        self.config   = config

        # Cube half-extent r: the per-frame grid is always SampleGrid ( -r, +r, step ).

        self.half_extent = float ( config.half_extent )

        # Grid / field cache, keyed on the resolution step. None step -> frame 1 always rebuilds; the
        # cached GaussianField is reused (same object) for every subsequent frame at the same step, so
        # ``field.grid`` identity is preserved across constant-step frames (asserted by a test).

        self._current_step  = None
        self._current_field = None

    #-------------------------------------------------------------------------------------------------------------------
    # Function: _field_for_step (internal)
    #
    # Description:
    #
    #   Return the GaussianField for a given resolution step, rebuilding the SampleGrid + GaussianField ONLY when the
    #   step differs from the cached step; otherwise return the cached field unchanged (same object). On the first call
    #   (cached step is None) or whenever step differs from the cached step, a fresh
    #   SampleGrid ( -r, +r, step ).build () + GaussianField ( grid ) is built (where r = config.half_extent) and
    #   cached. When step equals the cached step the SAME GaussianField (and therefore the same .grid) is returned
    #   unchanged, so grid identity is preserved across constant-step frames (asserted by a test). The grid spans the
    #   cube [ -r, +r ] at the given step. This is the grid / field cache keyed on the resolution step.
    #
    # Arguments:
    #
    #   step : The resolution step for this frame (from resolution_step).
    #
    # Returns:
    #
    #   The cached GaussianField for step (rebuilt iff the step changed).
    #-------------------------------------------------------------------------------------------------------------------

    def _field_for_step ( self, step ):

        # Return the GaussianField for a given resolution step, rebuilding only when the step changed.

        # Rebuild only on a step change (or the first frame, where the cached step is None).

        if step != self._current_step:

            grid = SampleGrid ( -self.half_extent, self.half_extent, step ).build ()

            self._current_field = GaussianField ( grid )
            self._current_step  = step

        # Return the cached field (freshly built or reused unchanged).

        return self._current_field

    #-------------------------------------------------------------------------------------------------------------------
    # Function: centers
    #
    # Description:
    #
    #   Return the Gaussian centres for a 1-based frame (subclass hook).
    #
    # Arguments:
    #
    #   frame : 1-based frame counter.
    #
    # Returns:
    #
    #   An iterable of ( cx, cy, cz ) centre triples for this frame.
    #-------------------------------------------------------------------------------------------------------------------

    @abc.abstractmethod
    def centers ( self, frame ):

        # Return the Gaussian centres for a 1-based frame (subclass hook).

        pass

    #-------------------------------------------------------------------------------------------------------------------
    # Function: style
    #
    # Description:
    #
    #   Return the resolved visual style for a 1-based frame (subclass hook).
    #
    # Arguments:
    #
    #   frame : 1-based frame counter.
    #
    # Returns:
    #
    #   The StyleState to apply for this frame.
    #-------------------------------------------------------------------------------------------------------------------

    @abc.abstractmethod
    def style ( self, frame ):

        # Return the resolved visual style for a 1-based frame (subclass hook).

        pass

    #-------------------------------------------------------------------------------------------------------------------
    # Function: variance
    #
    # Description:
    #
    #   Return the Gaussian variance v for a 1-based frame (subclass hook).
    #
    # Arguments:
    #
    #   frame : 1-based frame counter.
    #
    # Returns:
    #
    #   The variance v (float) applied to every centre this frame.
    #-------------------------------------------------------------------------------------------------------------------

    @abc.abstractmethod
    def variance ( self, frame ):

        # Return the Gaussian variance v for a 1-based frame (subclass hook).

        pass

    #-------------------------------------------------------------------------------------------------------------------
    # Function: resolution_step
    #
    # Description:
    #
    #   Return the mesh resolution step for a 1-based frame (subclass hook). Drives the grid / field cache: the field is
    #   rebuilt only when this value changes frame to frame (so a constant step reuses the same grid throughout).
    #
    # Arguments:
    #
    #   frame : 1-based frame counter.
    #
    # Returns:
    #
    #   The resolution step (float) for this frame's SampleGrid.
    #-------------------------------------------------------------------------------------------------------------------

    @abc.abstractmethod
    def resolution_step ( self, frame ):

        # Return the mesh resolution step for a 1-based frame (subclass hook).

        pass

    #-------------------------------------------------------------------------------------------------------------------
    # Function: advance_time
    #
    # Description:
    #
    #   Advance the subclass's own time / angle accumulator by one frame (subclass hook). Called by run () AFTER the
    #   per-frame field is built, so frame N's field uses the pre-increment parameters and the increment shows up only
    #   on frame N+1.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    @abc.abstractmethod
    def advance_time ( self ):

        # Advance the subclass's own time / angle accumulator by one frame (subclass hook).

        pass

    #-------------------------------------------------------------------------------------------------------------------
    # Function: run
    #
    # Description:
    #
    #   Drive the shared per-frame pipeline for a 1-based frame counter frame = 1 .. config.frames. Lifecycle:
    #   renderer.start (); if config.movie_path is set, open_movie ( path ) BEFORE the first frame; if not
    #   config.offscreen, show_interactive () (non-blocking). Then the per-frame loop (1-based, frames
    #   1 .. config.frames inclusive), each frame doing, IN THIS ORDER:
    #
    #     1. step = self.resolution_step ( frame ); field = self._field_for_step ( step ) (rebuild the grid only on a
    #        step change, else reuse the same objects).
    #     2. centers = self.centers ( frame ); v = self.variance ( frame ).
    #     3. volume = field.sum_field ( centers, v ).
    #     4. mesh = extract_isosurface ( volume, field.grid, config.isovalue, config.contour_backend ).
    #     5. style = self.style ( frame ); renderer.set_mesh ( mesh, style ); set_camera ( style.view );
    #        set_axes ( style ); render ().
    #     6. if config.movie_path: renderer.write_frame ().
    #     7. self.advance_time () - AFTER the field is built.
    #     8. STOP if renderer.requested_stop (ESC / window-close), checked each iteration.
    #
    #   Stops when the frame budget is exhausted or the renderer requests a stop (ESC / window-close); offscreen has no
    #   key events, so the frame budget is the authoritative stop there. The renderer is always closed via
    #   renderer.close () in try / finally, even if a frame raises.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   The number of frames actually rendered (config.frames unless a stop fired early).
    #-------------------------------------------------------------------------------------------------------------------

    def run ( self ):

        # Run the animation: drive the shared per-frame pipeline for config.frames frames.

        config = self.config

        # Build the renderer's VTK state once; open the movie writer (if recording) BEFORE the first
        # frame; open the live window (non-blocking) when not headless. close () is guaranteed below.

        self.renderer.start ()

        frames_rendered = 0

        try:

            # Streamed recording is opened before the loop so the first write_frame has a writer.

            if config.movie_path:

                self.renderer.open_movie ( config.movie_path )

            # Interactive (non-headless) runs open the live window non-blocking; the loop owns cadence.

            if not config.offscreen:

                self.renderer.show_interactive ()

            # Interactive playback is paced to the scene fps (the MATLAB loopDelay equivalent) so the
            # live window plays at the intended speed and has time to redraw + service mouse events
            # between frames; offscreen recording is NOT paced (it records as fast as possible).

            interactive          = not config.offscreen
            frame_target_seconds = ( 1.0 / config.fps ) if config.fps else 0.0

            # Per-frame loop: 1-based, frames 1 .. config.frames inclusive (mind the off-by-one).

            for frame in range ( 1, config.frames + 1 ):

                # Mark the start of this frame so interactive playback can be paced to the scene fps.

                frame_start = time.perf_counter ()

                # Step 1: the field for this frame's resolution step (rebuilt only on a step change).

                step  = self.resolution_step ( frame )
                field = self._field_for_step ( step )

                # Step 2: the per-frame centres and variance.

                centers = self.centers ( frame )
                v       = self.variance ( frame )

                # Step 3: superpose the centres into the scalar volume.

                volume = field.sum_field ( centers, v )

                # Step 4: contour the volume into the metaball mesh (pure-data filter, no GL).

                mesh = extract_isosurface (
                    volume,
                    field.grid,
                    config.isovalue,
                    config.contour_backend,
                )

                # Step 5: resolve the style and drive the renderer (mesh, camera, axes, render).

                style = self.style ( frame )

                self.renderer.set_mesh ( mesh, style )
                self.renderer.set_camera ( style.view )
                self.renderer.set_axes ( style )
                self.renderer.render ()

                # Step 6: record the frame if a movie is being written.

                if config.movie_path:

                    self.renderer.write_frame ()

                frames_rendered += 1

                # Step 7: advance the subclass's time AFTER the field was built, so the increment shows
                # up only on frame N+1, never on the frame whose field we just summed.

                self.advance_time ()

                # Step 8: honour an ESC / window-close stop (always False offscreen).

                if self.renderer.requested_stop:

                    break

                # Step 9: pace interactive playback to the scene fps so the live window plays at the
                # intended speed and stays responsive (no sleep when recording offscreen).

                if interactive and frame_target_seconds > 0.0:

                    elapsed = time.perf_counter () - frame_start

                    if elapsed < frame_target_seconds:

                        time.sleep ( frame_target_seconds - elapsed )

        finally:

            # Always release the renderer's VTK state, even if a frame raised.

            self.renderer.close ()

        # Return the number of frames actually rendered to the caller.

        return frames_rendered


#-----------------------------------------------------------------------------------------------------------------------
# Public surface.
#-----------------------------------------------------------------------------------------------------------------------

__all__ = [ "BaseScene" ]

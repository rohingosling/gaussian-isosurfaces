#-----------------------------------------------------------------------------------------------------------------------
# Module:  cinematic.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   The 5-blob cinematic scene (port of Gaussian3DAnimation.m). It is a thin BaseScene subclass that supplies only the
#   frame-dependent inputs; the field, isosurface, renderer, and frame loop are the shared BaseScene machinery.
#
#   - Five coupled, hand-coded orbits with variance v = 1.25.
#   - A keyframe-driven style / camera / resolution schedule over a ~60 s timeline (1200 frames at fps 20).
#   - Optional MP4 recording.
#
#   It overrides the five abstract hooks as follows:
#
#   - centers       : motion.cinematic_centers, threading the stale f3x coupling.
#   - style         : style.resolve_style ( ..., style.cinematic_keyframes ( ... ) ).
#   - variance      : config.variance (1.25, constant).
#   - resolution_step : the per-band style.cinematic_resolution_step schedule, or the --resolution constant override.
#   - advance_time  : advances all five per-blob phases by motion.CINEMATIC_PHASE_INCREMENT.
#
#   Two non-obvious behaviours live in motion / style and are merely DRIVEN here, never altered:
#
#   - The stale f3x coupling: centers ( frame ) feeds the PREVIOUS frame's f3x to this frame and stores this frame's f3x
#     for the next - so frame N+1's f1z reads frame N's f3x (0.0 on frame 1 => f1z = 1.3 * sin ( t1 / 3 ) = 0 at
#     t1 = 0). This reproduces the original MATLAB coupling exactly.
#   - The kf4 style / resolution operator mismatch: resolve_style is already RED / Phong at frame 1000 (frame >= kf4)
#     while cinematic_resolution_step is still step 1.0 (frame > kf4). Both match the MATLAB behaviour and are left
#     un-unified so each stays a faithful port of its original.
#
#   Public surface:
#   - CinematicScene ( BaseScene ) with default_config ().
#-----------------------------------------------------------------------------------------------------------------------

import numpy as np

from .base    import BaseScene
from ..config import AppConfig
from ..motion import cinematic_centers, CINEMATIC_PHASE_INCREMENT
from ..style  import resolve_style, cinematic_keyframes, cinematic_resolution_step


#-----------------------------------------------------------------------------------------------------------------------
# Class: CinematicScene
#
# Description:
#
#   The 5-blob cinematic scene - a thin BaseScene subclass (port of Gaussian3DAnimation.m). It supplies only the
#   frame-dependent inputs through the five abstract hooks:
#
#   - Everything below the scene layer (field, isosurface, renderer, frame loop) is the shared BaseScene machinery.
#   - All the orbit / schedule math lives in motion and style.
#   - This class just threads the cross-frame motion state and selects the per-frame schedule values.
#
#   Cross-frame state (the only mutable scene state):
#
#   - _t_vec        : the five per-blob phases [t0, t1, t2, t3, t4], all starting at 0 and advanced together by
#                     advance_time (called by BaseScene AFTER the field is built).
#   - _previous_f3x : the PREVIOUS frame's f3x (0.0 on frame 1), threaded forward by centers to reproduce the
#                     deliberate stale f1z coupling.
#
# Attributes:
#
#   _t_vec        : Length-5 numpy.ndarray of per-blob phases [t0..t4] (starts all-zero).
#   _previous_f3x : The previous frame's f3x (the stale read; 0.0 before the first frame).
#   _keyframes    : The style.CinematicKeyframes band boundaries for config.fps, precomputed once so style () need not
#                   rebuild them per frame.
#-----------------------------------------------------------------------------------------------------------------------

class CinematicScene ( BaseScene ):

    #-------------------------------------------------------------------------------------------------------------------
    # Function: __init__
    #
    # Description:
    #
    #   Store the injected renderer + config and initialise the cross-frame motion state. Beyond the BaseScene wiring,
    #   this also:
    #
    #   - Initialises the five-phase vector to all-zero.
    #   - Sets the stale f3x to 0.0, so frame 1's f1z is 0.
    #   - Precomputes the keyframe-band boundaries for config.fps.
    #
    # Arguments:
    #
    #   renderer : The renderer to drive (an renderer.IsosurfaceRenderer or a GL-free stub exposing the same per-frame +
    #              lifecycle methods). Injected so the loop is testable without an OpenGL context.
    #   config   : The config.AppConfig single source of truth.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def __init__ ( self, renderer, config ):

        # Store the injected renderer + config and initialise the cross-frame motion state.

        super ().__init__ ( renderer, config )

        # The five per-blob phases [t0..t4], all starting at 0. Advanced together each frame by
        # advance_time (BaseScene calls it AFTER the field is built).

        self._t_vec = np.zeros ( 5 )

        # The stale f3x: 0.0 before the first frame, so frame 1's f1z = 1.3 * sin ( t1 / 3 ) = 0 at
        # t1 = 0. Threaded forward by centers () each frame.

        self._previous_f3x = 0.0

        # Keyframe-band boundaries for this fps, precomputed once (constant for the whole run).

        self._keyframes = cinematic_keyframes ( config.fps )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: centers
    #
    # Description:
    #
    #   Return the five blob centres for a 1-based frame, threading the stale f3x coupling. Calls
    #   cinematic_centers ( self._t_vec, self._previous_f3x ):
    #
    #   - The PREVIOUS frame's f3x feeds this frame's f1z (the stale read).
    #   - THIS frame's f3x is then stored back into self._previous_f3x for the next frame.
    #   - BaseScene calls this hook EXACTLY ONCE per frame, BEFORE advance_time, so updating _previous_f3x here
    #     correctly reproduces the coupling: frame N+1's f1z reads frame N's f3x.
    #   - The phase vector _t_vec is NOT advanced here - that is advance_time's job.
    #
    # Arguments:
    #
    #   frame : 1-based frame counter (unused; the centres depend only on the threaded state).
    #
    # Returns:
    #
    #   A (5, 3) numpy.ndarray of blob centres [f0, f1, f2, f3, f4] for this frame.
    #-------------------------------------------------------------------------------------------------------------------

    def centers ( self, frame ):

        # Return the five blob centres for a 1-based frame, threading the stale f3x coupling.

        # Evaluate this frame's orbits, reading the PREVIOUS frame's f3x for the stale f1z coupling.

        frame_result = cinematic_centers ( self._t_vec, self._previous_f3x )

        # Store THIS frame's f3x so the NEXT frame's f1z reads it (the stale-read thread).

        self._previous_f3x = frame_result.f3x

        # Return this frame's five centres.

        return frame_result.centers

    #-------------------------------------------------------------------------------------------------------------------
    # Function: style
    #
    # Description:
    #
    #   Return the resolved cinematic style for a 1-based frame (the keyframe-band schedule). Delegates to
    #   resolve_style ( frame, self._keyframes ), which implements the render-style schedule. Its final band switches on
    #   the frame >= kf4 operator, so the style is already red / Phong at frame 1000 - matching the MATLAB schedule.
    #
    # Arguments:
    #
    #   frame : 1-based frame counter.
    #
    # Returns:
    #
    #   The style.StyleState to apply for this frame.
    #-------------------------------------------------------------------------------------------------------------------

    def style ( self, frame ):

        # Return the keyframe-scheduled cinematic style for this frame.

        # Return the keyframe-scheduled style for this frame.

        return resolve_style ( frame, self._keyframes )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: variance
    #
    # Description:
    #
    #   Return the Gaussian variance v for a 1-based frame (constant 1.25 for the cinematic scene).
    #
    # Arguments:
    #
    #   frame : 1-based frame counter (unused; the cinematic variance is fixed).
    #
    # Returns:
    #
    #   The variance v from config.variance (1.25 for the cinematic scene).
    #-------------------------------------------------------------------------------------------------------------------

    def variance ( self, frame ):

        # Return the Gaussian variance v for a 1-based frame (constant for the cinematic scene).

        # Return the fixed cinematic variance.

        return self.config.variance

    #-------------------------------------------------------------------------------------------------------------------
    # Function: resolution_step
    #
    # Description:
    #
    #   Return the mesh resolution step for a 1-based frame. There are two sources:
    #
    #   - If config.resolution_step is set (the --resolution CLI override) it wins: a single constant step for every
    #     frame.
    #   - Otherwise the per-band schedule cinematic_resolution_step ( frame, config.fps ) applies. Its final band uses
    #     the frame > kf4 operator, so the step carries over one frame past the style switch (frame 1000 -> step 1.0,
    #     frame 1001 -> 0.75). The style band switches a frame earlier (frame >= kf4); this one-frame mismatch matches
    #     the MATLAB behaviour and is left as-is so each stays a faithful port of its original.
    #
    # Arguments:
    #
    #   frame : 1-based frame counter.
    #
    # Returns:
    #
    #   The resolution step (float) for this frame's SampleGrid.
    #-------------------------------------------------------------------------------------------------------------------

    def resolution_step ( self, frame ):

        # Return the mesh resolution step for a 1-based frame (the per-band schedule, or the override).

        # The --resolution override (a constant step) beats the per-band schedule.

        if self.config.resolution_step is not None:

            return self.config.resolution_step

        # No override: use the per-band schedule (incl. the kf4 carry-over; NOT the style operator).

        return cinematic_resolution_step ( frame, self.config.fps )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: advance_time
    #
    # Description:
    #
    #   Advance every per-blob phase by CINEMATIC_PHASE_INCREMENT (all five by 2*pi/150). Called by BaseScene AFTER the
    #   per-frame field is built, so frame N's surface uses the pre-increment phases and the increment shows up only on
    #   frame N+1.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def advance_time ( self ):

        # Advance every per-blob phase by CINEMATIC_PHASE_INCREMENT.

        # Advance all five phases by the shared per-frame increment.

        self._t_vec = self._t_vec + CINEMATIC_PHASE_INCREMENT

    #-------------------------------------------------------------------------------------------------------------------
    # Function: default_config
    #
    # Description:
    #
    #   Return the authoritative default configuration for the cinematic scene. A thin delegate to
    #   AppConfig.for_scene ( 'cinematic' ) (half_extent 8.0, variance 1.25, fps 20, frames 1200, resolution_step
    #   None -> per-band schedule, isovalue 0.5, green grid, perspective projection, black background).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   A frozen config.AppConfig with the cinematic scene's defaults.
    #-------------------------------------------------------------------------------------------------------------------

    @classmethod
    def default_config ( cls ) -> AppConfig:

        # Return the authoritative default configuration for the cinematic scene.

        # Delegate to the authoritative per-scene defaults.

        return AppConfig.for_scene ( "cinematic" )


#-----------------------------------------------------------------------------------------------------------------------
# Public surface.
#-----------------------------------------------------------------------------------------------------------------------

__all__ = [ "CinematicScene" ]

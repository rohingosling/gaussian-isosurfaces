#-----------------------------------------------------------------------------------------------------------------------
# Module:  swarm.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   The 8-particle swarm scene (port of Gaussian3DTest01.m). Eight ParameterRotate-driven particles on
#   a fixed step-0.25 grid (49^3) with v = 1.0, a single non-scheduled style, a black background, a
#   green [0 0.5 0] grid, and a stable [-6,6]^3 box. A thin BaseScene subclass overriding the five
#   abstract hooks:
#
#   - centers: motion.swarm_centers, passing the current shared angle vector T straight in (the per-
#     particle phase split already lives in swarm_centers).
#   - style: style.swarm_style ( config.wireframe, config.oblique ) - solid blue Phong by default,
#     white wireframe via --wireframe, view (0,0) front-on or (45,22.5) via --oblique; always
#     orthographic.
#   - variance: config.variance (1.0).
#   - resolution_step: constant config.resolution_step (0.25), so BaseScene builds the grid once and
#     reuses it.
#   - advance_time: advances ALL THREE components of T by motion.SWARM_PHASE_INCREMENT (pi/8192 per
#     frame).
#
#   Unlike the cinematic scene there is NO stale cross-frame coupling: the only mutable scene state is
#   the shared angle vector self._t_vec (starts [0, 0, 0]), and centers has NO side effect - it just
#   reads the current T. advance_time (called by BaseScene AFTER the field is built) advances it, so
#   frame N's surface uses the pre-increment T.
#
#   The MATLAB original is ESC-only / unbounded; the port pins a default budget of 600 frames in this
#   scene's per-scene config so the --frames swarm default has a home.
#
#   OPTIONAL pi-labelled HUD: the verbatim MATLAB x-label format is pinned in the tested
#   SwarmScene.hud_label helper, but its on-screen overlay is OMITTED - the renderer
#   exposes no text method, so the live HUD is simply not drawn. The helper is NOT wired into run /
#   the renderer; it exists only so a future wiring is correct.
#
#   Public surface:
#   - SwarmScene ( BaseScene ) with default_config ().
#-----------------------------------------------------------------------------------------------------------------------

import numpy as np

from .base    import BaseScene
from ..config import AppConfig
from ..motion import swarm_centers, SWARM_PHASE_INCREMENT
from ..style  import swarm_style


#-----------------------------------------------------------------------------------------------------------------------
# Class: SwarmScene
#
# Description:
#
#   The 8-particle swarm scene - a thin BaseScene subclass (port of Gaussian3DTest01.m). It supplies
#   only the frame-dependent inputs through the five abstract hooks:
#
#   - Everything below the scene layer (field, isosurface, renderer, frame loop) is the shared
#     BaseScene machinery.
#   - All the orbit / phase-split math lives in motion.swarm_centers and the single style lives in
#     style.swarm_style - this class just threads the shared angle vector and selects the style flags.
#   - There is NO stale cross-frame coupling (unlike the cinematic scene): the only mutable state is
#     the angle vector, and centers has no side effect.
#
#   Cross-frame state (the only mutable scene state):
#   - _t_vec: the shared length-3 angle vector T, starting [0, 0, 0] and advanced by advance_time
#     (called by BaseScene AFTER the field is built) so frame N uses the pre-increment T. ALL THREE
#     components advance together by SWARM_PHASE_INCREMENT (pi/8192) per frame.
#
# Attributes:
#
#   _t_vec : Length-3 numpy.ndarray shared angle vector T (starts all-zero); the only mutable scene
#            state. Passed straight into swarm_centers (which already applies the per-particle phase
#            split) and advanced by advance_time.
#-----------------------------------------------------------------------------------------------------------------------

class SwarmScene ( BaseScene ):

    #-------------------------------------------------------------------------------------------------------------------
    # Function: __init__
    #
    # Description:
    #
    #   Store the injected renderer + config and initialise the shared angle vector. Beyond the
    #   BaseScene wiring, this initialises the angle vector T to all-zero ([0, 0, 0]). There is no
    #   stale-read state to seed (the swarm has no cross-frame coupling), so centers is side-effect-
    #   free.
    #
    # Arguments:
    #
    #   renderer : The renderer to drive (an renderer.IsosurfaceRenderer or a GL-free stub exposing the
    #              same per-frame + lifecycle methods). Injected so the loop is testable without an
    #              OpenGL context.
    #   config   : The config.AppConfig single source of truth.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def __init__ ( self, renderer, config ):

        # Store the injected renderer + config and initialise the shared angle vector.

        super ().__init__ ( renderer, config )

        # The shared angle vector T, starting [0, 0, 0]. Advanced together each frame by advance_time
        # (BaseScene calls it AFTER the field is built). All three components share the
        # SWARM_PHASE_INCREMENT (pi/8192) advance.

        self._t_vec = np.zeros ( 3 )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: centers
    #
    # Description:
    #
    #   Return the eight swarm particle centres for a 1-based frame from the current angle vector.
    #   Delegates to swarm_centers ( self._t_vec ) (n_particles defaults to 8):
    #
    #   - The current shared angle vector T is passed straight in, and swarm_centers already applies the
    #     per-particle ParameterRotate call including the angle-vs-amplitude phase split - so this method
    #     MUST NOT re-apply or double-count any of that.
    #   - Unlike the cinematic scene this hook has NO side effect (no stale read to thread); _t_vec is
    #     advanced by advance_time, not here.
    #
    # Arguments:
    #
    #   frame : 1-based frame counter (unused; the centres depend only on the shared angle vector).
    #
    # Returns:
    #
    #   An (8, 3) numpy.ndarray of particle centres for this frame.
    #-------------------------------------------------------------------------------------------------------------------

    def centers ( self, frame ):

        # Return the eight swarm particle centres for a 1-based frame from the current angle vector.

        # Pass the current shared angle vector T straight into swarm_centers (which already applies
        # the per-particle phase split). Do NOT advance T or apply any offset here.

        return swarm_centers ( self._t_vec )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: style
    #
    # Description:
    #
    #   Return the single, non-scheduled swarm style for a 1-based frame (from the CLI flags). Delegates
    #   to swarm_style ( self.config.wireframe, self.config.oblique ): the swarm has ONE style (not a
    #   keyframe schedule), and the two flags select it:
    #
    #   - wireframe: toggles solid blue Phong (default) vs white wireframe (lighting off).
    #   - oblique: toggles the front-on view (0,0) (default) vs the oblique view (45,22.5).
    #   - The projection is always orthographic.
    #
    # Arguments:
    #
    #   frame : 1-based frame counter (unused; the swarm style is fixed for the whole run).
    #
    # Returns:
    #
    #   The style.StyleState to apply for this frame.
    #-------------------------------------------------------------------------------------------------------------------

    def style ( self, frame ):

        # Return the single, non-scheduled swarm style for a 1-based frame (from the CLI flags).

        # Return the single swarm style selected by the wireframe / oblique flags (always ortho).

        return swarm_style ( self.config.wireframe, self.config.oblique )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: variance
    #
    # Description:
    #
    #   Return the Gaussian variance v for a 1-based frame (constant 1.0 for the swarm scene).
    #
    # Arguments:
    #
    #   frame : 1-based frame counter (unused; the swarm variance is fixed).
    #
    # Returns:
    #
    #   The variance v from config.variance (1.0 for the swarm scene).
    #-------------------------------------------------------------------------------------------------------------------

    def variance ( self, frame ):

        # Return the Gaussian variance v for a 1-based frame (constant 1.0 for the swarm scene).

        # Return the fixed swarm variance.

        return self.config.variance

    #-------------------------------------------------------------------------------------------------------------------
    # Function: resolution_step
    #
    # Description:
    #
    #   Return the mesh resolution step for a 1-based frame (constant 0.25 for the swarm scene). The
    #   swarm has no resolution schedule: config.resolution_step is a single constant step (0.25 by
    #   default, or the --resolution override) for every frame, so BaseScene builds the grid once (49^3)
    #   and reuses it. It is never None for the swarm, but for safety this falls back to 0.25 if it ever
    #   were.
    #
    # Arguments:
    #
    #   frame : 1-based frame counter (unused; the swarm step is constant).
    #
    # Returns:
    #
    #   The resolution step (float) for this frame's SampleGrid.
    #-------------------------------------------------------------------------------------------------------------------

    def resolution_step ( self, frame ):

        # Return the mesh resolution step for a 1-based frame (constant 0.25 for the swarm scene).

        # A single constant step for every frame (so the grid is built once and reused); fall back to
        # 0.25 for safety if the config step is somehow unset (it never is for the swarm).

        if self.config.resolution_step is not None:

            return self.config.resolution_step

        return 0.25

    #-------------------------------------------------------------------------------------------------------------------
    # Function: advance_time
    #
    # Description:
    #
    #   Advance all three components of the shared angle vector by SWARM_PHASE_INCREMENT (pi/8192).
    #   Called by BaseScene AFTER the per-frame field is built, so frame N's surface uses the pre-
    #   increment T and the increment shows up only on frame N+1. Every component of T advances by the
    #   SAME pi/8192 per frame (a slow advance).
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

        # Advance all three components of the shared angle vector by SWARM_PHASE_INCREMENT (pi/8192).

        # Advance all three components of T by the shared per-frame increment (pi/8192).

        self._t_vec = self._t_vec + SWARM_PHASE_INCREMENT

    #-------------------------------------------------------------------------------------------------------------------
    # Function: default_config
    #
    # Description:
    #
    #   Return the authoritative default configuration for the swarm scene. A thin delegate to
    #   AppConfig.for_scene ( 'swarm' ) (half_extent 6.0, variance 1.0, fps 60, frames 600,
    #   resolution_step 0.25 (constant), isovalue 0.5, green grid (0,0.5,0), orthographic projection,
    #   black background).
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   A frozen config.AppConfig with the swarm scene's defaults.
    #-------------------------------------------------------------------------------------------------------------------

    @classmethod
    def default_config ( cls ) -> AppConfig:

        # Return the authoritative default configuration for the swarm scene.

        # Delegate to the authoritative per-scene defaults.

        return AppConfig.for_scene ( "swarm" )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: hud_label (OPTIONAL HUD; omitted on-screen)
    #
    # Description:
    #
    #   Format the OPTIONAL pi-labelled x-label for a given (pre-increment) T(1). This pins the verbatim
    #   MATLAB x-label format strcat ( '\pi =', ' ', num2str ( T(1), 3 ) ). Two MATLAB quirks are
    #   reproduced exactly:
    #
    #   - The label is MISLABELLED: it prints the raw numeric T(1) value, NOT divided by pi.
    #   - MATLAB strcat strips trailing whitespace from each char argument, so the lone ' ' is dropped -
    #     giving a space INSIDE "\pi =" but NONE between '=' and the number (e.g. "\pi =0").
    #     num2str ( x, 3 ) is 3 SIGNIFICANT digits, whose practical Python equivalent is f"{x:.3g}"
    #     (num2str(0,3)='0'; num2str(0.000383495,3)='0.000383').
    #
    #   The label uses the PRE-increment T(1) (consistent with the field). The renderer exposes NO text
    #   method, so the on-screen overlay is OMITTED (the live HUD is simply not drawn).
    #   This helper is NOT wired into run / the renderer; it exists only so a future wiring is correct.
    #
    # Arguments:
    #
    #   t_first : The first component of the (pre-increment) angle vector T (T(1)).
    #
    # Returns:
    #
    #   The verbatim x-label string (e.g. hud_label ( 0.0 ) == "\pi =0").
    #-------------------------------------------------------------------------------------------------------------------

    @staticmethod
    def hud_label ( t_first ) -> str:

        # Format the OPTIONAL pi-labelled x-label for a given (pre-increment) T(1).

        # Verbatim MATLAB format: a space INSIDE "\pi =" but NONE before the number (strcat trims the
        # lone ' '), and 3-significant-digit formatting of the RAW T(1) value (the mislabel).

        return "\\pi =" + f"{float ( t_first ):.3g}"


#-----------------------------------------------------------------------------------------------------------------------
# Public surface.
#-----------------------------------------------------------------------------------------------------------------------

__all__ = [ "SwarmScene" ]

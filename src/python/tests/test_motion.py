#-----------------------------------------------------------------------------------------------------------------------
# Module:  test_motion.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Independent verification of gaussian_isosurfaces.motion.
#
#   This test file is an INDEPENDENT VERIFIER. It does NOT reuse motion.py's helpers to produce expected values; instead
#   every expected value is re-derived inside this file directly from the governing equations and the MATLAB source
#   (ParameterRotate.m, Gaussian3DAnimation.m, Gaussian3DTest01.m). motion.py is imported ONLY to obtain the values
#   under test.
#
#   Independent re-derivation summary (fixtures_method):
#
#     * parameter_rotate (ParameterRotate.m 9-11): component 1 = origin + amplitude*sin(period + frequency*angle);
#       components 2,3 use cos. Re-implemented here as plain scalar math.
#
#     * cinematic_centers (Gaussian3DAnimation.m 98-122): the full per-frame orbit block is re-implemented from scratch
#       in _independent_cinematic_frame, preserving the exact statement order and the deliberate STALE read (f1z reads
#       the PREVIOUS frame's f3x). A driver advances the five phases by ti = 2*pi/150 AFTER each frame, threading the
#       stale f3x forward, simulating >= 10 frames starting from t = 0.
#
#     * swarm_centers (Gaussian3DTest01.m 116): the ParameterRotate call is re-expanded by hand with the phase split -
#       angle = T + n*pi/256 feeds ONLY the trig argument, while the amplitude uses raw n*T, with amplitude component 3
#       the constant 4. A driver advances T by +pi/8192 per component per frame, starting [0,0,0], for >= 10 frames.
#-----------------------------------------------------------------------------------------------------------------------

import math

import numpy as np
import pytest

# Import ONLY the functions under test. Expected values are computed independently below.

from gaussian_isosurfaces.motion import (
    parameter_rotate,
    cinematic_centers,
    swarm_centers,
)

# =====================================================================================================================
# Independent re-implementations (the "second implementation"). These are written directly from the
# governing equations and the MATLAB source, and deliberately do NOT call motion.py.
# =====================================================================================================================

#-----------------------------------------------------------------------------------------------------------------------
# Function: _independent_parameter_rotate
#
# Description:
#
#   Independent port of ParameterRotate.m. Component 1 uses sine; components 2 and 3 use cosine:
#   Xr[i] = O[i] + A[i] * trig ( P[i] + F[i] * T[i] ).
#
# Arguments:
#
#   angle     : Per-axis angle vector T.
#   origin    : Per-axis origin offset vector O.
#   amplitude : Per-axis amplitude vector A.
#   period    : Per-axis phase/period vector P.
#   frequency : Per-axis frequency vector F.
#
# Returns:
#
#   The ( x, y, z ) rotated point as a tuple.
#-----------------------------------------------------------------------------------------------------------------------

def _independent_parameter_rotate ( angle, origin, amplitude, period, frequency ):

    # Independent port of ParameterRotate.m (sine on component 1, cosine on components 2 and 3).

    x = origin [ 0 ] + amplitude [ 0 ] * math.sin ( period [ 0 ] + frequency [ 0 ] * angle [ 0 ] )
    y = origin [ 1 ] + amplitude [ 1 ] * math.cos ( period [ 1 ] + frequency [ 1 ] * angle [ 1 ] )
    z = origin [ 2 ] + amplitude [ 2 ] * math.cos ( period [ 2 ] + frequency [ 2 ] * angle [ 2 ] )

    return ( x, y, z )

# Cinematic radius factors, re-derived independently from rd = 1.3 (Gaussian3DAnimation.m 69-75).
# These are intentionally NOT imported from motion.py.

_RD = 1.3
_R0 = 1.0 * _RD
_R1 = 2.0 * _RD
_R2 = 3.0 * _RD
_R3 = 4.0 * _RD
_R4 = 1.5 * _RD

_CINEMATIC_TI = 2.0 * math.pi / 150.0


#-----------------------------------------------------------------------------------------------------------------------
# Function: _independent_cinematic_frame
#
# Description:
#
#   Independent port of the cinematic orbit block (Gaussian3DAnimation.m 98-122). Reproduces the EXACT statement order.
#   Critically, f1z is computed BEFORE the new f3x is written, so it reads the stale (previous-frame) f3x passed in as
#   previous_f3x.
#
# Arguments:
#
#   t0           : Phase for blob 0.
#   t1           : Phase for blob 1.
#   t2           : Phase for blob 2.
#   t3           : Phase for blob 3.
#   t4           : Phase for blob 4.
#   previous_f3x : The previous frame's f3x value (the stale value read by f1z).
#
# Returns:
#
#   ( centers_list, this_frame_f3x ) where centers_list is [[f0x,f0y,f0z], ... [f4...]].
#-----------------------------------------------------------------------------------------------------------------------

def _independent_cinematic_frame ( t0, t1, t2, t3, t4, previous_f3x ):

    # Independent port of the cinematic orbit block, preserving statement order and the stale f3x read.

    # Blob 0 (self-contained, t0).

    f0x = _R0 * math.sin ( 2 * t0 )
    f0y = _R0 / 2 * math.cos ( t0 / 2 )
    f0z = _R0 / 3 * math.cos ( -t0 )

    # Blob 1 (f1z reads the STALE previous-frame f3x).

    f1x = _R1 * math.sin ( -t1 )
    f1y = _R1 / 2 * math.cos ( 2 * t1 )
    f1z = ( previous_f3x + _R1 / 2 ) * math.sin ( t1 / 3 )

    # Blob 2 (self-contained, t2).

    f2x = _R2 * math.sin ( t2 )
    f2y = _R2 / 3 * math.cos ( t2 / 2 * 4 )
    f2z = _R2 * math.cos ( t2 / 3 )

    # Blob 3 (f3x reads CURRENT f0x; f3y reads CURRENT f2y).

    f3x = ( f0x + _R3 ) * math.sin ( t3 )
    f3y = ( f2y + _R3 / 2 ) * math.cos ( t3 )
    f3z = _R3 / 3 * math.cos ( -t3 * 4 )

    # Blob 4 (self-contained, t4).

    f4x = _R4 * 2 * math.cos ( -t4 )
    f4y = -_R4 * math.sin ( t4 / 2 )
    f4z = _R4 / 2 * math.cos ( t4 * 2 )

    centers = [
        [ f0x, f0y, f0z ],
        [ f1x, f1y, f1z ],
        [ f2x, f2y, f2z ],
        [ f3x, f3y, f3z ],
        [ f4x, f4y, f4z ],
    ]

    return ( centers, f3x )


#-----------------------------------------------------------------------------------------------------------------------
# Function: _simulate_independent_cinematic
#
# Description:
#
#   Independently simulate the cinematic scene for n_frames. Starts all five phases at 0, threads the stale f3x
#   (initial 0.0), and advances every phase by ti = 2*pi/150 AFTER each frame is evaluated.
#
# Arguments:
#
#   n_frames : Number of frames to simulate.
#
# Returns:
#
#   A list of ( t_vec, centers, this_frame_f3x, stale_f3x_used ) tuples, one per frame.
#-----------------------------------------------------------------------------------------------------------------------

def _simulate_independent_cinematic ( n_frames ):

    # Independently simulate the cinematic scene, threading the stale f3x and post-frame phase increment.

    t0           = t1 = t2 = t3 = t4 = 0.0
    previous_f3x = 0.0
    history      = []

    for _ in range ( n_frames ):

        t_vec             = [ t0, t1, t2, t3, t4 ]
        centers, this_f3x = _independent_cinematic_frame ( t0, t1, t2, t3, t4, previous_f3x )

        history.append (
            {
                "t_vec": list ( t_vec ),
                "centers": centers,
                "this_f3x": this_f3x,
                "stale_f3x": previous_f3x,
            }
        )

        # Advance phases AFTER computing positions, then thread this frame's f3x forward.

        previous_f3x = this_f3x
        t0 += _CINEMATIC_TI
        t1 += _CINEMATIC_TI
        t2 += _CINEMATIC_TI
        t3 += _CINEMATIC_TI
        t4 += _CINEMATIC_TI

    return history

# Swarm constants, re-derived independently (Gaussian3DTest01.m 36-37, 122).

_SWARM_PER_FRAME_INCREMENT = math.pi / 8192.0   # Ti/8 = (pi/1024)/8 per component per frame.
_SWARM_N                   = 8


#-----------------------------------------------------------------------------------------------------------------------
# Function: _independent_swarm_frame
#
# Description:
#
#   Independent port of the swarm particle loop (Gaussian3DTest01.m 116). For each 1-based particle n the
#   ParameterRotate arguments are expanded BY HAND with the phase split:
#
#     angle     = T + n*pi/256                          (offset enters ONLY the trig argument)
#     origin    = [0, 0, 0]
#     amplitude = [4*sin(n*T[0]), 4*cos(n*T[1]), 4]      (raw n*T; component 3 is the constant 4)
#     period    = [-n*pi/2, n*pi/5, n*pi/7]
#     frequency = [n*pi/3, n*pi/5, n*pi/2]
#
# Arguments:
#
#   t_vec       : The current T vector [T0, T1, T2].
#   n_particles : Number of particles to expand.
#
# Returns:
#
#   A list of [x, y, z] centres.
#-----------------------------------------------------------------------------------------------------------------------

def _independent_swarm_frame ( t_vec, n_particles ):

    # Independent port of the swarm particle loop, expanding ParameterRotate by hand with the phase split.

    centers = []

    for n in range ( 1, n_particles + 1 ):

        # Phase split: offset only the angle that feeds the trig argument.

        angle = [
            t_vec [ 0 ] + n * math.pi / 256.0,
            t_vec [ 1 ] + n * math.pi / 256.0,
            t_vec [ 2 ] + n * math.pi / 256.0,
        ]
        origin    = [ 0.0, 0.0, 0.0 ]
        amplitude = [ 4.0 * math.sin ( n * t_vec [ 0 ] ), 4.0 * math.cos ( n * t_vec [ 1 ] ), 4.0 ]
        period    = [ -n * math.pi / 2.0, n * math.pi / 5.0, n * math.pi / 7.0 ]
        frequency = [ n * math.pi / 3.0, n * math.pi / 5.0, n * math.pi / 2.0 ]

        x, y, z = _independent_parameter_rotate ( angle, origin, amplitude, period, frequency )
        centers.append ( [ x, y, z ] )

    return centers


#-----------------------------------------------------------------------------------------------------------------------
# Function: _simulate_independent_swarm
#
# Description:
#
#   Independently simulate the swarm scene for n_frames. Starts T at [0,0,0] and advances every component by +pi/8192
#   AFTER each frame.
#
# Arguments:
#
#   n_frames    : Number of frames to simulate.
#   n_particles : Number of particles per frame.
#
# Returns:
#
#   A list of ( t_vec, centers ) per frame.
#-----------------------------------------------------------------------------------------------------------------------

def _simulate_independent_swarm ( n_frames, n_particles ):

    # Independently simulate the swarm scene, advancing T by +pi/8192 per component after each frame.

    t_vec   = [ 0.0, 0.0, 0.0 ]
    history = []

    for _ in range ( n_frames ):

        centers = _independent_swarm_frame ( t_vec, n_particles )
        history.append ( { "t_vec": list ( t_vec ), "centers": centers } )

        # Advance T after the particle loop (the field uses the pre-increment T).

        t_vec = [ component + _SWARM_PER_FRAME_INCREMENT for component in t_vec ]

    return history

# =====================================================================================================================
# parameter_rotate tests.
# =====================================================================================================================

# A spread of (angle, origin, amplitude, period, frequency) samples, including negative components,
# non-trivial phases, and asymmetric per-axis values so a sin/cos swap would be caught.

_PARAMETER_ROTATE_SAMPLES = [
    ( [ 0.0, 0.0, 0.0 ], [ 0.0, 0.0, 0.0 ], [ 1.0, 1.0, 1.0 ], [ 0.0, 0.0, 0.0 ], [ 1.0, 1.0, 1.0 ] ),
    ( [ 1.0, 2.0, 3.0 ], [ 0.5, -0.5, 2.0 ], [ 2.0, 3.0, 4.0 ], [ 0.1, 0.2, 0.3 ], [ 1.0, 0.5, 2.0 ] ),
    ( [ math.pi, math.pi / 2, 0.25 ], [ -1.0, 1.0, 0.0 ], [ 4.0, -2.0, 1.5 ], [ -math.pi / 2, math.pi / 5, math.pi / 7 ], [ 0.3, 1.7, -0.9 ] ),
    ( [ -0.7, 0.4, -1.2 ], [ 3.0, 3.0, -3.0 ], [ 0.5, 0.5, 0.5 ], [ 2.0, -1.0, 0.5 ], [ -1.0, 2.0, 3.0 ] ),
    ( [ 5.0, -5.0, 10.0 ], [ 0.0, 0.0, 0.0 ], [ 1.25, 2.5, 3.75 ], [ math.pi / 3, math.pi / 6, math.pi / 9 ], [ 0.2, 0.4, 0.6 ] ),
]


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_parameter_rotate_matches_component_equations
#
# Description:
#
#   parameter_rotate matches the independent sin/cos component equations (sine comp1, cosine comp2/3).
#
# Arguments:
#
#   angle     : Per-axis angle vector for the parametrized sample.
#   origin    : Per-axis origin offset vector for the parametrized sample.
#   amplitude : Per-axis amplitude vector for the parametrized sample.
#   period    : Per-axis phase/period vector for the parametrized sample.
#   frequency : Per-axis frequency vector for the parametrized sample.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( "angle, origin, amplitude, period, frequency", _PARAMETER_ROTATE_SAMPLES )
def test_parameter_rotate_matches_component_equations ( angle, origin, amplitude, period, frequency ):

    # parameter_rotate matches the independent sin/cos component equations (sine comp1, cosine comp2/3).

    actual = np.asarray ( parameter_rotate ( angle, origin, amplitude, period, frequency ), dtype = float )
    expected = np.asarray (
        _independent_parameter_rotate ( angle, origin, amplitude, period, frequency ),
        dtype = float
    )

    assert actual.shape == ( 3, )
    np.testing.assert_allclose ( actual, expected, rtol = 1e-12, atol = 1e-12 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_parameter_rotate_uses_sine_for_component_one_only
#
# Description:
#
#   Assert directly that component 1 is sine and components 2/3 are cosine (not the reverse). With angle 0, period 0,
#   frequency 1, amplitude 1: sin(0) = 0, cos(0) = 1. A sine-vs-cosine swap would flip these, so this pins the trig
#   assignment explicitly.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_parameter_rotate_uses_sine_for_component_one_only ():

    # Assert directly that component 1 is sine and components 2/3 are cosine (not the reverse).

    result = np.asarray (
        parameter_rotate (
            angle     = [ 0.0, 0.0, 0.0 ],
            origin    = [ 0.0, 0.0, 0.0 ],
            amplitude = [ 1.0, 1.0, 1.0 ],
            period    = [ 0.0, 0.0, 0.0 ],
            frequency = [ 1.0, 1.0, 1.0 ],
        ),
        dtype = float,
    )

    # sine comp1 -> 0; cosine comp2/comp3 -> 1.

    np.testing.assert_allclose ( result, [ 0.0, 1.0, 1.0 ], rtol = 0.0, atol = 1e-15 )

# =====================================================================================================================
# cinematic_centers tests.
# =====================================================================================================================

_CINEMATIC_FRAME_COUNT = 12   # >= 10 frames simulated.


#-----------------------------------------------------------------------------------------------------------------------
# Function: _drive_motion_cinematic
#
# Description:
#
#   Drive the function-under-test cinematic_centers across n_frames the same way a scene would: phases start at 0,
#   advance by ti = 2*pi/150 after each frame, threading f3x forward. This uses ONLY the public output (centers, f3x) of
#   cinematic_centers to thread state; it does not use any independent re-derivation, so the threading itself is
#   exercised faithfully.
#
# Arguments:
#
#   n_frames : Number of frames to drive.
#
# Returns:
#
#   A list of per-frame dicts containing t_vec, centers, f3x, and stale_f3x_input.
#-----------------------------------------------------------------------------------------------------------------------

def _drive_motion_cinematic ( n_frames ):

    # Drive cinematic_centers across n_frames using only its public output to thread state.

    ti           = 2.0 * math.pi / 150.0
    t_vec        = np.zeros ( 5, dtype = float )
    previous_f3x = 0.0
    frames       = []

    for _ in range ( n_frames ):

        result = cinematic_centers ( t_vec, previous_f3x = previous_f3x )
        frames.append (
            {
                "t_vec": t_vec.copy (),
                "centers": np.asarray ( result.centers, dtype = float ),
                "f3x": float ( result.f3x ),
                "stale_f3x_input": previous_f3x,
            }
        )
        previous_f3x = float ( result.f3x )
        t_vec        = t_vec + ti

    return frames


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_cinematic_frame1_f1z_uses_zero_stale_f3x
#
# Description:
#
#   Frame 1: f1z == 1.3 * sin(t1/3) with stale f3x == 0.0, and since t1 == 0, f1z == 0.0. (1.3 here is r1/2 = 2.6/2;
#   with t1 = 0, sin(0) = 0, so f1z must be exactly 0.0.)
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_cinematic_frame1_f1z_uses_zero_stale_f3x ():

    # Frame 1: f1z == 1.3 * sin(t1/3) with stale f3x == 0.0, and since t1 == 0, f1z == 0.0.

    result = cinematic_centers ( np.zeros ( 5 ), previous_f3x = 0.0 )
    f1z    = float ( result.centers [ 1 ] [ 2 ] )

    # Independent expected: (0.0 + r1/2) * sin(0/3) = 1.3 * 0 = 0.0.

    expected_f1z = ( 0.0 + _R1 / 2 ) * math.sin ( 0.0 / 3.0 )
    assert expected_f1z == 0.0
    assert f1z == pytest.approx ( 0.0, abs = 1e-15 )
    assert f1z == pytest.approx ( expected_f1z, abs = 1e-15 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_cinematic_f1z_uses_previous_frame_f3x
#
# Description:
#
#   A later frame's f1z must use the PREVIOUS frame's f3x (stale), NOT the current frame's f3x. Re-derive independently:
#   at frame k (k >= 3), f1z = (prev_f3x + r1/2) * sin(t1/3), where prev_f3x is frame (k-1)'s f3x. Assert it does NOT
#   equal the same formula using the CURRENT frame's f3x (these differ once f3x has evolved away from 0).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_cinematic_f1z_uses_previous_frame_f3x ():

    # A later frame's f1z must use the PREVIOUS frame's f3x (stale), NOT the current frame's f3x.

    independent   = _simulate_independent_cinematic ( _CINEMATIC_FRAME_COUNT )
    actual_frames = _drive_motion_cinematic ( _CINEMATIC_FRAME_COUNT )

    # Use frame index 4 (the 5th frame) where f3x is well away from 0.

    k        = 4
    t1       = independent [ k ] [ "t_vec" ] [ 1 ]
    prev_f3x = independent [ k - 1 ] [ "this_f3x" ]
    curr_f3x = independent [ k ] [ "this_f3x" ]

    # Sanity: the stale and current f3x genuinely differ at this frame.

    assert abs ( prev_f3x - curr_f3x ) > 1e-6

    f1z_actual = float ( actual_frames [ k ] [ "centers" ] [ 1 ] [ 2 ] )

    # Independent expected uses the PREVIOUS frame's f3x.

    f1z_expected_stale   = ( prev_f3x + _R1 / 2 ) * math.sin ( t1 / 3 )
    f1z_if_current_wrong = ( curr_f3x + _R1 / 2 ) * math.sin ( t1 / 3 )

    assert f1z_actual == pytest.approx ( f1z_expected_stale, rel = 1e-12, abs = 1e-12 )
    assert abs ( f1z_actual - f1z_if_current_wrong ) > 1e-6

    # Also assert the f3x the function reports for the previous frame is the one used here.

    reported_prev_f3x = float ( actual_frames [ k - 1 ] [ "f3x" ] )
    assert reported_prev_f3x == pytest.approx ( prev_f3x, rel = 1e-12, abs = 1e-12 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_cinematic_f3x_uses_current_frame_f0x
#
# Description:
#
#   f3x must use the CURRENT frame's f0x: f3x == (f0x + r3) * sin(t3), recomputed independently.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_cinematic_f3x_uses_current_frame_f0x ():

    # f3x must use the CURRENT frame's f0x: f3x == (f0x + r3) * sin(t3), recomputed independently.

    independent   = _simulate_independent_cinematic ( _CINEMATIC_FRAME_COUNT )
    actual_frames = _drive_motion_cinematic ( _CINEMATIC_FRAME_COUNT )

    for k in range ( _CINEMATIC_FRAME_COUNT ):

        centers    = actual_frames [ k ] [ "centers" ]
        f0x        = float ( centers [ 0 ] [ 0 ] )
        f3x_actual = float ( centers [ 3 ] [ 0 ] )

        t3           = independent [ k ] [ "t_vec" ] [ 3 ]
        f3x_expected = ( f0x + _R3 ) * math.sin ( t3 )

        assert f3x_actual == pytest.approx ( f3x_expected, rel = 1e-12, abs = 1e-12 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_cinematic_f3y_uses_current_frame_f2y
#
# Description:
#
#   f3y must use the CURRENT frame's f2y: f3y == (f2y + r3/2) * cos(t3), recomputed independently.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_cinematic_f3y_uses_current_frame_f2y ():

    # f3y must use the CURRENT frame's f2y: f3y == (f2y + r3/2) * cos(t3), recomputed independently.

    independent   = _simulate_independent_cinematic ( _CINEMATIC_FRAME_COUNT )
    actual_frames = _drive_motion_cinematic ( _CINEMATIC_FRAME_COUNT )

    for k in range ( _CINEMATIC_FRAME_COUNT ):

        centers    = actual_frames [ k ] [ "centers" ]
        f2y        = float ( centers [ 2 ] [ 1 ] )
        f3y_actual = float ( centers [ 3 ] [ 1 ] )

        t3           = independent [ k ] [ "t_vec" ] [ 3 ]
        f3y_expected = ( f2y + _R3 / 2 ) * math.cos ( t3 )

        assert f3y_actual == pytest.approx ( f3y_expected, rel = 1e-12, abs = 1e-12 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_cinematic_all_centers_match_independent_first_frames
#
# Description:
#
#   All five centres for frames 1..10+ match the fully independent re-derivation to tol <= 1e-12. The independent
#   simulation reproduces the exact statement order, the stale-f3x threading, and the post-frame phase increment of
#   ti = 2*pi/150.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_cinematic_all_centers_match_independent_first_frames ():

    # All five centres for frames 1..10+ match the fully independent re-derivation to tol <= 1e-12.

    independent   = _simulate_independent_cinematic ( _CINEMATIC_FRAME_COUNT )
    actual_frames = _drive_motion_cinematic ( _CINEMATIC_FRAME_COUNT )

    assert _CINEMATIC_FRAME_COUNT >= 10

    for k in range ( _CINEMATIC_FRAME_COUNT ):

        expected = np.asarray ( independent [ k ] [ "centers" ], dtype = float )
        actual   = np.asarray ( actual_frames [ k ] [ "centers" ], dtype = float )

        assert actual.shape == ( 5, 3 )
        np.testing.assert_allclose (
            actual,
            expected,
            rtol    = 1e-12,
            atol    = 1e-12,
            err_msg = f"cinematic centres mismatch at frame index {k}",
        )

        # The reported f3x must equal the centres[3][0] (internal consistency) and the independent f3x.

        assert float ( actual_frames [ k ] [ "f3x" ] ) == pytest.approx (
            float ( actual [ 3 ] [ 0 ] ), rel = 1e-12, abs = 1e-12
        )
        assert float ( actual_frames [ k ] [ "f3x" ] ) == pytest.approx (
            independent [ k ] [ "this_f3x" ], rel = 1e-12, abs = 1e-12
        )

# =====================================================================================================================
# swarm_centers tests.
# =====================================================================================================================

_SWARM_FRAME_COUNT = 12   # >= 10 frames simulated.


#-----------------------------------------------------------------------------------------------------------------------
# Function: _drive_motion_swarm
#
# Description:
#
#   Drive the function-under-test swarm_centers across n_frames: T starts [0,0,0] and advances by +pi/8192 per component
#   after each frame.
#
# Arguments:
#
#   n_frames    : Number of frames to drive.
#   n_particles : Number of particles per frame.
#
# Returns:
#
#   A list of per-frame dicts containing t_vec and centers.
#-----------------------------------------------------------------------------------------------------------------------

def _drive_motion_swarm ( n_frames, n_particles ):

    # Drive swarm_centers across n_frames, advancing T by +pi/8192 per component after each frame.

    increment = math.pi / 8192.0
    t_vec     = np.zeros ( 3, dtype = float )
    frames    = []

    for _ in range ( n_frames ):

        centers = np.asarray ( swarm_centers ( t_vec, n_particles = n_particles ), dtype = float )
        frames.append ( { "t_vec": t_vec.copy (), "centers": centers } )
        t_vec = t_vec + increment

    return frames


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_swarm_all_centers_match_independent_first_frames
#
# Description:
#
#   All eight particle centres for frames 1..10+ match the independent re-derivation to tol <= 1e-12.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_swarm_all_centers_match_independent_first_frames ():

    # All eight particle centres for frames 1..10+ match the independent re-derivation to tol <= 1e-12.

    independent   = _simulate_independent_swarm ( _SWARM_FRAME_COUNT, _SWARM_N )
    actual_frames = _drive_motion_swarm ( _SWARM_FRAME_COUNT, _SWARM_N )

    assert _SWARM_FRAME_COUNT >= 10

    for k in range ( _SWARM_FRAME_COUNT ):

        expected = np.asarray ( independent [ k ] [ "centers" ], dtype = float )
        actual   = np.asarray ( actual_frames [ k ] [ "centers" ], dtype = float )

        assert actual.shape == ( _SWARM_N, 3 )
        np.testing.assert_allclose (
            actual,
            expected,
            rtol    = 1e-12,
            atol    = 1e-12,
            err_msg = f"swarm centres mismatch at frame index {k}",
        )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_swarm_trig_argument_uses_offset_amplitude_uses_raw
#
# Description:
#
#   Pin the phase split: the trig argument uses T + n*pi/256 while the amplitude uses raw n*T, and amplitude component 3
#   is the constant 4. Strategy:
#
#   - Pick a frame where T != 0 so that n*pi/256 actually changes the trig argument.
#   - Assert the function DOES match the correct independent re-derivation, but does NOT match two WRONG variants:
#     - WRONG-A: offset applied to the amplitude's n*T too (n*T + n*pi/256 inside the sin/cos amp).
#     - WRONG-B: no offset anywhere (plain n*T in the trig argument).
#   - Assert component 3's amplitude is genuinely constant (== 4) by checking against a variant where component 3
#     amplitude were 4*cos(n*T[2]).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_swarm_trig_argument_uses_offset_amplitude_uses_raw ():

    # Pin the phase split: the trig argument uses T + n*pi/256 while the amplitude uses raw n*T (comp 3 constant 4).

    # Use a non-zero T so the offset matters.

    t_vec       = np.array ( [ 0.3, 0.5, 0.7 ], dtype = float )
    n_particles = _SWARM_N

    actual = np.asarray ( swarm_centers ( t_vec, n_particles = n_particles ), dtype = float )

    correct = np.asarray ( _independent_swarm_frame ( list ( t_vec ), n_particles ), dtype = float )

    # WRONG-A: amplitude also receives the n*pi/256 offset.

    wrong_a = []
    for n in range ( 1, n_particles + 1 ):
        angle = [ t_vec [ axis ] + n * math.pi / 256.0 for axis in range ( 3 ) ]
        amplitude = [
            4.0 * math.sin ( n * t_vec [ 0 ] + n * math.pi / 256.0 ),
            4.0 * math.cos ( n * t_vec [ 1 ] + n * math.pi / 256.0 ),
            4.0,
        ]
        period    = [ -n * math.pi / 2.0, n * math.pi / 5.0, n * math.pi / 7.0 ]
        frequency = [ n * math.pi / 3.0, n * math.pi / 5.0, n * math.pi / 2.0 ]
        wrong_a.append ( _independent_parameter_rotate ( angle, [ 0.0, 0.0, 0.0 ], amplitude, period, frequency ) )
    wrong_a = np.asarray ( wrong_a, dtype = float )

    # WRONG-B: no offset anywhere (plain n*T in trig argument).

    wrong_b = []
    for n in range ( 1, n_particles + 1 ):
        angle     = [ t_vec [ axis ] for axis in range ( 3 ) ]
        amplitude = [ 4.0 * math.sin ( n * t_vec [ 0 ] ), 4.0 * math.cos ( n * t_vec [ 1 ] ), 4.0 ]
        period    = [ -n * math.pi / 2.0, n * math.pi / 5.0, n * math.pi / 7.0 ]
        frequency = [ n * math.pi / 3.0, n * math.pi / 5.0, n * math.pi / 2.0 ]
        wrong_b.append ( _independent_parameter_rotate ( angle, [ 0.0, 0.0, 0.0 ], amplitude, period, frequency ) )
    wrong_b = np.asarray ( wrong_b, dtype = float )

    # The function must match the correct split exactly.

    np.testing.assert_allclose ( actual, correct, rtol = 1e-12, atol = 1e-12 )

    # And must NOT match either wrong variant (the differences must be material).

    assert not np.allclose ( actual, wrong_a, rtol = 1e-9, atol = 1e-9 )
    assert not np.allclose ( actual, wrong_b, rtol = 1e-9, atol = 1e-9 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_swarm_amplitude_component_three_is_constant_four
#
# Description:
#
#   Amplitude component 3 is the CONSTANT 4 (no trig). Verify on a frame where a trig-based amplitude would change the
#   value, where the z-centre is D(3) = 4 * cos ( n*pi/7 + n*pi/2 * (T[2] + n*pi/256) ):
#
#   - Independently recompute D(3) with amp = 4 (constant) and confirm the function's z-centre matches it.
#   - Build a variant with amp = 4*cos(n*T[2]) and assert the function does NOT match it (on a frame where
#     cos(n*T[2]) != 1, so the two models genuinely differ).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_swarm_amplitude_component_three_is_constant_four ():

    # Amplitude component 3 is the CONSTANT 4 (no trig).

    # Frame with T[2] != 0 so that 4*cos(n*T[2]) differs from 4 for at least some n.

    t_vec       = np.array ( [ 0.0, 0.0, 0.9 ], dtype = float )
    n_particles = _SWARM_N

    actual = np.asarray ( swarm_centers ( t_vec, n_particles = n_particles ), dtype = float )

    # Correct model: constant amplitude 4 in component 3.

    correct_z      = []
    wrong_z        = []
    any_difference = False
    for n in range ( 1, n_particles + 1 ):
        trig_arg = n * math.pi / 7.0 + n * math.pi / 2.0 * ( t_vec [ 2 ] + n * math.pi / 256.0 )
        correct_z.append ( 4.0 * math.cos ( trig_arg ) )

        # WRONG variant: amplitude uses 4*cos(n*T[2]) instead of constant 4.

        wrong_amp = 4.0 * math.cos ( n * t_vec [ 2 ] )
        wrong_z.append ( wrong_amp * math.cos ( trig_arg ) )

        if abs ( wrong_amp - 4.0 ) > 1e-6:
            any_difference = True

    correct_z = np.asarray ( correct_z, dtype = float )
    wrong_z   = np.asarray ( wrong_z, dtype = float )
    actual_z  = actual [ :, 2 ]

    # The frame must actually distinguish the two models.

    assert any_difference

    np.testing.assert_allclose ( actual_z, correct_z, rtol = 1e-12, atol = 1e-12 )
    assert not np.allclose ( actual_z, wrong_z, rtol = 1e-9, atol = 1e-9 )

#-----------------------------------------------------------------------------------------------------------------------
# Module:  motion.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Stateless orbit math and per-frame centre generators.
#
#   Preserves the original in-loop evaluation ORDER and cross-coupling:
#
#   - Cinematic scene: the orbit equations read one another within a frame (f3x uses this-frame f0x; f3y uses this-frame
#     f2y), while f1z reads the PREVIOUS frame's f3x - a deliberate stale read, 0.0 on the first frame.
#   - Swarm scene: the angle fed into the trig is T + n*pi/256 while the amplitude uses the raw n*T (the phase-split),
#     with a constant amplitude of 4 in component 3.
#
#   Public surface:
#
#   - parameter_rotate(angle, origin, amplitude, period, frequency) - sin/cos orbit primitive.
#   - cinematic_centers(t_vec, previous_f3x) - 5 ordered, coupled hand-coded orbits.
#   - swarm_centers(t_vec, n_particles) - 8 ParameterRotate particles.
#
#   MATLAB origins: ParameterRotate.m; orbit block of Gaussian3DAnimation.m (lines ~98-122); swarm loop of
#   Gaussian3DTest01.m (lines ~104-122).
#
#   This module is PURE MATH - it imports only math/numpy and MUST NOT import pyvista or vtk.
#-----------------------------------------------------------------------------------------------------------------------

import math
from typing import NamedTuple

import numpy as np


#-----------------------------------------------------------------------------------------------------------------------
# Cinematic-scene constants.
#
# Radius factors are derived from the displacement scaling factor rd = 1.3. The base angular increment ti = 2*pi/150 is
# applied identically to all five per-blob phases. Phase incrementing is the SCENE's responsibility
# (BaseScene.advance_time); these constants are exposed so the scene can advance t_vec by CINEMATIC_PHASE_INCREMENT each
# frame.
#-----------------------------------------------------------------------------------------------------------------------

CINEMATIC_DISPLACEMENT_SCALE = 1.3                         # rd - displacement-from-origin scaling factor.

CINEMATIC_RADIUS_0 = 1.0 * CINEMATIC_DISPLACEMENT_SCALE    # r0 = 1.30
CINEMATIC_RADIUS_1 = 2.0 * CINEMATIC_DISPLACEMENT_SCALE    # r1 = 2.60
CINEMATIC_RADIUS_2 = 3.0 * CINEMATIC_DISPLACEMENT_SCALE    # r2 = 3.90
CINEMATIC_RADIUS_3 = 4.0 * CINEMATIC_DISPLACEMENT_SCALE    # r3 = 5.20
CINEMATIC_RADIUS_4 = 1.5 * CINEMATIC_DISPLACEMENT_SCALE    # r4 = 1.95

CINEMATIC_PHASE_INCREMENT = 2.0 * math.pi / 150.0         # ti - per-frame phase advance (all five phases share it).


#-----------------------------------------------------------------------------------------------------------------------
# Swarm-scene constants.
#
# The angle vector T advances by Ti/8 each frame, where Ti = [pi/1024]*3; this works out to +pi/8192 per component per
# frame. Phase incrementing is the SCENE's responsibility; this constant is exposed so the scene can advance the angle
# vector by SWARM_PHASE_INCREMENT each frame.
#-----------------------------------------------------------------------------------------------------------------------

SWARM_BASE_INCREMENT  = math.pi / 1024.0                  # i  - base angular increment used to build Ti.
SWARM_PHASE_INCREMENT = SWARM_BASE_INCREMENT / 8.0        # Ti/8 = pi/8192 - per-frame advance of every T component.

SWARM_PARTICLE_COUNT = 8                                  # N - particle (centre) count; loop n = 1..N.


#-----------------------------------------------------------------------------------------------------------------------
# Class: CinematicFrame
#
# Description:
#
#   The result of one cinematic-scene orbit evaluation - the return type for cinematic_centers. A stateless cinematic
#   frame returns BOTH:
#
#   - the five centres, and
#   - THIS frame's f3x, so the caller can feed it back as the next frame's previous_f3x.
#
#   Returning f3x reproduces the stale-read coupling without any hidden module state.
#
# Attributes:
#
#   centers : Array of shape (5, 3) - the five blob centres [f0, f1, f2, f3, f4] for this frame, each row [x, y, z].
#   f3x     : This frame's f3x value. The caller passes it back as the NEXT frame's previous_f3x so that f1z reads the
#             previous frame's f3x (the deliberate stale read).
#-----------------------------------------------------------------------------------------------------------------------

class CinematicFrame ( NamedTuple ):

    centers: np.ndarray
    f3x:     float


#-----------------------------------------------------------------------------------------------------------------------
# Function: parameter_rotate
#
# Description:
#
#   Map per-axis angle / origin / amplitude / period / frequency vectors to a 3D position. Parametric orbit primitive
#   (port of ParameterRotate.m): component 1 uses SINE, components 2 and 3 use COSINE. For each axis i the position is
#   origin[i] + amplitude[i] * trig(period[i] + frequency[i] * angle[i]).
#
# Arguments:
#
#   angle     : Length-3 angle vector T.
#   origin    : Length-3 origin (location) vector O.
#   amplitude : Length-3 amplitude vector A.
#   period    : Length-3 period / phase vector P.
#   frequency : Length-3 frequency vector F.
#
# Returns:
#
#   A length-3 numpy.ndarray of dtype float - the rotated position Xr.
#-----------------------------------------------------------------------------------------------------------------------

def parameter_rotate ( angle, origin, amplitude, period, frequency ):

    # Map per-axis angle / origin / amplitude / period / frequency vectors to a 3D position.

    # Promote every argument to a length-3 float array so component-wise math is vectorised and the
    # caller may pass lists, tuples, or arrays interchangeably.

    angle     = np.asarray ( angle, dtype = float )
    origin    = np.asarray ( origin, dtype = float )
    amplitude = np.asarray ( amplitude, dtype = float )
    period    = np.asarray ( period, dtype = float )
    frequency = np.asarray ( frequency, dtype = float )

    # Evaluate the orbit per axis: SINE for component 1, COSINE for components 2 and 3.

    rotated_position       = np.empty ( 3, dtype = float )
    rotated_position [ 0 ] = origin [ 0 ] + amplitude [ 0 ] * np.sin ( period [ 0 ] + frequency [ 0 ] * angle [ 0 ] )
    rotated_position [ 1 ] = origin [ 1 ] + amplitude [ 1 ] * np.cos ( period [ 1 ] + frequency [ 1 ] * angle [ 1 ] )
    rotated_position [ 2 ] = origin [ 2 ] + amplitude [ 2 ] * np.cos ( period [ 2 ] + frequency [ 2 ] * angle [ 2 ] )

    # Return the rotated position to the caller.

    return rotated_position


#-----------------------------------------------------------------------------------------------------------------------
# Function: cinematic_centers
#
# Description:
#
#   Compute the five cinematic blob centres for one frame, preserving the EXACT statement order and inter-blob coupling
#   of Gaussian3DAnimation.m (a port of its orbit block).
#
#   This function is STATELESS: the only cross-frame state - last frame's f3x - is passed in as previous_f3x and the new
#   f3x is returned, so the caller can thread it forward. The five orbits MUST be evaluated in the literal statement
#   order below:
#
#       1. f0x, f0y, f0z          (self-contained: t0)
#       2. f1x, f1y, f1z          (f1z reads the PREVIOUS frame's f3x - STALE)
#       3. f2x, f2y, f2z          (self-contained: t2)
#       4. f3x, f3y, f3z          (f3x reads CURRENT f0x; f3y reads CURRENT f2y)
#       5. f4x, f4y, f4z          (self-contained: t4)
#
#   Two consequences of this order matter:
#
#   - f1z is computed BEFORE the new f3x is written, so it genuinely reads the prior value. On frame 1 previous_f3x is
#     0.0, giving f1z == 1.3 * sin(t1/3).
#   - Phase incrementing (t_vec += CINEMATIC_PHASE_INCREMENT, applied to every component AFTER the positions are
#     computed) is the SCENE's responsibility, NOT this function's.
#
# Arguments:
#
#   t_vec        : Length-5 per-blob phase vector [t0, t1, t2, t3, t4] for this frame.
#   previous_f3x : The previous frame's f3x (default 0.0 for the first frame). f1z reads this stale value.
#
# Returns:
#
#   A CinematicFrame named tuple (centers, f3x) where centers has shape (5, 3) (rows [f0, f1, f2, f3, f4]) and f3x is
#   this frame's value to thread to the next frame.
#-----------------------------------------------------------------------------------------------------------------------

def cinematic_centers ( t_vec, previous_f3x = 0.0 ):

    # Compute the five cinematic blob centres for one frame, preserving exact statement order and inter-blob coupling.

    # Unpack the per-blob phases. These are independent scalars (NOT a single shared angle); each
    # blob's orbit is driven by its own phase even though every phase advances by the same increment.

    t_vec = np.asarray ( t_vec, dtype = float )

    t0 = float ( t_vec [ 0 ] )
    t1 = float ( t_vec [ 1 ] )
    t2 = float ( t_vec [ 2 ] )
    t3 = float ( t_vec [ 3 ] )
    t4 = float ( t_vec [ 4 ] )

    # Radius factors (module constants), bound to short names so the orbit expressions below match
    # the MATLAB source literally.

    r0 = CINEMATIC_RADIUS_0
    r1 = CINEMATIC_RADIUS_1
    r2 = CINEMATIC_RADIUS_2
    r3 = CINEMATIC_RADIUS_3
    r4 = CINEMATIC_RADIUS_4

    # Blob 0 (first) - self-contained, driven by t0.

    f0x = r0 * math.sin ( 2 * t0 )
    f0y = r0 / 2 * math.cos ( t0 / 2 )
    f0z = r0 / 3 * math.cos ( -t0 )

    # Blob 1 (second) - f1z reads the STALE (previous-frame) f3x. Computed BEFORE the new f3x is
    # written below, exactly as the original statement order requires.

    f1x = r1 * math.sin ( -t1 )
    f1y = r1 / 2 * math.cos ( 2 * t1 )
    f1z = ( previous_f3x + r1 / 2 ) * math.sin ( t1 / 3 )

    # Blob 2 (third) - self-contained, driven by t2.

    f2x = r2 * math.sin ( t2 )
    f2y = r2 / 3 * math.cos ( t2 / 2 * 4 )
    f2z = r2 * math.cos ( t2 / 3 )

    # Blob 3 (fourth) - f3x reads the CURRENT-frame f0x; f3y reads the CURRENT-frame f2y (both were
    # computed above, so these are NOT stale).

    f3x = ( f0x + r3 ) * math.sin ( t3 )
    f3y = ( f2y + r3 / 2 ) * math.cos ( t3 )
    f3z = r3 / 3 * math.cos ( -t3 * 4 )

    # Blob 4 (fifth) - self-contained, driven by t4.

    f4x = r4 * 2 * math.cos ( -t4 )
    f4y = -r4 * math.sin ( t4 / 2 )
    f4z = r4 / 2 * math.cos ( t4 * 2 )

    # Assemble the five centres in row order [f0, f1, f2, f3, f4].

    centers = np.array (
        [
            [ f0x, f0y, f0z ],
            [ f1x, f1y, f1z ],
            [ f2x, f2y, f2z ],
            [ f3x, f3y, f3z ],
            [ f4x, f4y, f4z ],
        ],
        dtype = float,
    )

    # Return the centres and THIS frame's f3x so the caller can thread it to the next frame.

    return CinematicFrame ( centers = centers, f3x = f3x )


#-----------------------------------------------------------------------------------------------------------------------
# Function: swarm_centers
#
# Description:
#
#   Compute the swarm particle centres for one frame by driving each particle through parameter_rotate (a port of the
#   n = 1:N loop of Gaussian3DTest01.m).
#
#   For each 1-BASED particle index n = 1 .. n_particles the parameter_rotate call uses the EXACT argument forms (note
#   the angle vs amplitude phase split):
#
#       angle     = t_vec + n*pi/256                              (n*pi/256 enters ONLY the trig argument)
#       origin    = [0, 0, 0]
#       amplitude = [4*sin(n*t_vec[0]), 4*cos(n*t_vec[1]), 4]     (raw n*t_vec; component 3 is the CONSTANT 4)
#       period    = [-n*pi/2, n*pi/5, n*pi/7]
#       frequency = [n*pi/3, n*pi/5, n*pi/2]
#
#   Two details are load-bearing:
#
#   - The n*pi/256 phase offset is added to EVERY component of the angle vector but NEVER to the amplitude (which uses
#     the raw n*t_vec). The amplitude's third component is the constant 4 (no trig).
#   - The angle-vector increment (t_vec += SWARM_PHASE_INCREMENT, i.e. +pi/8192 per component per frame) is the SCENE's
#     responsibility, NOT this function's.
#
# Arguments:
#
#   t_vec       : Length-3 shared angle vector T for this frame.
#   n_particles : Number of particles N (default 8).
#
# Returns:
#
#   A numpy.ndarray of shape (n_particles, 3) - one [x, y, z] centre per particle.
#-----------------------------------------------------------------------------------------------------------------------

def swarm_centers ( t_vec, n_particles = SWARM_PARTICLE_COUNT ):

    # Compute the swarm particle centres for one frame by driving each particle through parameter_rotate.

    t_vec = np.asarray ( t_vec, dtype = float )

    # Accumulate one centre per particle. The loop is 1-BASED to match the MATLAB ``n = 1:N`` (n
    # appears as a multiplier in every argument, so the indexing base is load-bearing).

    centers = np.empty ( ( n_particles, 3 ), dtype = float )

    for n in range ( 1, n_particles + 1 ):

        # Phase split: the n*pi/256 offset enters ONLY the trig argument (the angle vector), while
        # the amplitude uses the raw n*t_vec.

        angle     = t_vec + n * math.pi / 256.0
        origin    = [ 0.0, 0.0, 0.0 ]
        amplitude = [ 4.0 * math.sin ( n * t_vec [ 0 ] ), 4.0 * math.cos ( n * t_vec [ 1 ] ), 4.0 ]
        period    = [ -n * math.pi / 2.0, n * math.pi / 5.0, n * math.pi / 7.0 ]
        frequency = [ n * math.pi / 3.0, n * math.pi / 5.0, n * math.pi / 2.0 ]

        centers [ n - 1 ] = parameter_rotate ( angle, origin, amplitude, period, frequency )

    # Return all particle centres to the caller.

    return centers

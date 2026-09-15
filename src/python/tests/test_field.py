#-----------------------------------------------------------------------------------------------------------------------
# Module:  test_field.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Independent verification suite for gaussian_isosurfaces.field, written by an INDEPENDENT VERIFIER. It exercises the
#   public surface of field.py ( gaussian3d, SampleGrid, GaussianField ) but never copies internal logic to produce its
#   expected numbers; every expected value is derived from first principles:
#
#   - A verified numeric reference table, treated as ground truth.
#   - A clean second computation using the mathematically-equivalent exp(p * log a) identity, which is a DIFFERENT
#     formulation than field.py's a ** (ex + ey + ez) power form, so a match is genuine cross-validation.
#
#   Coverage:
#
#   - The kernel and its base-a quirk (the centre peak is a**0 == 1, not the distribution factor a).
#   - Superposition (the summed field is the exact element-wise sum of single bumps).
#   - Grid construction (MATLAB colon-operator inclusive-endpoint semantics).
#   - The canonical axis convention end-to-end (orientation guard on a named axis).
#   - Numeric field-parity to rel tol <= 1e-9.
#
#   No pyvista / vtk import appears anywhere: the math core is pure and these tests run without any rendering stack.
#-----------------------------------------------------------------------------------------------------------------------

import math

import numpy as np
import pytest

from gaussian_isosurfaces.field import gaussian3d, SampleGrid, GaussianField


#-----------------------------------------------------------------------------------------------------------------------
# Independent re-derivation helpers
#
# These compute expected values WITHOUT reusing field.py's a ** (ex + ey + ez) form. They use the identity
# Z = exp( -(ln a / (2 v^2)) * r^2 ), which is the same mathematics expressed in a structurally different way, so a
# match constitutes genuine cross-validation rather than a tautology.
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: reference_distribution_factor
#
# Description:
#
#   Independent a = sqrt(2*pi) / v, ordered differently than field.py's (1/v)*sqrt.
#
# Arguments:
#
#   v : Gaussian width (standard deviation) parameter.
#
# Returns:
#
#   The distribution factor a = sqrt(2*pi) / v.
#-----------------------------------------------------------------------------------------------------------------------

def reference_distribution_factor ( v ):

    # Compute the distribution factor a = sqrt(2*pi) / v independently of field.py.

    return math.sqrt ( 2.0 * math.pi ) / v


#-----------------------------------------------------------------------------------------------------------------------
# Function: reference_kernel_via_exp
#
# Description:
#
#   Independent kernel value via the exp(p * log a) identity, NOT the a**p power form.
#   Z = exp( ( -r^2 / (2 v^2) ) * ln a ),  with  a = sqrt(2*pi)/v.
#
# Arguments:
#
#   v : Gaussian width (standard deviation) parameter.
#   r : Distance from the bump centre.
#
# Returns:
#
#   The kernel value Z computed via the exp(p * log a) identity.
#-----------------------------------------------------------------------------------------------------------------------

def reference_kernel_via_exp ( v, r ):

    # Compute the kernel value via the exp(p * log a) identity rather than the power form.

    a        = reference_distribution_factor ( v )
    exponent = -( r ** 2 ) / ( 2.0 * v ** 2 )

    return math.exp ( exponent * math.log ( a ) )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_distribution_factor_matches_reference
#
# Description:
#
#   Confirm the distribution factor a equals sqrt(2*pi)/v exactly. a is not directly exposed by field.py, so it is
#   probed indirectly and read back from the implementation:
#
#   - At distance r the base-a kernel equals a ** (-r^2 / (2 v^2)); inverting at the r where the exponent is -1
#     recovers a.
#   - For v = 1 the exponent is -1 at r = sqrt(2); for v = 1.25 at r = sqrt(2)*v.
#   - We then recover a as value ** (-1 / exponent).
#
# Arguments:
#
#   v          : Gaussian width (standard deviation) parameter.
#   expected_a : Expected distribution factor value for the parametrised v.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize (
    "v, expected_a",
    [
        ( 1.0, 2.5066282746310002 ),
        ( 1.25, 2.0053026197048003 ),
    ],
)
def test_distribution_factor_matches_reference ( v, expected_a ):

    # Verify the distribution factor a equals sqrt(2*pi)/v, probed indirectly via the kernel.

    # Cross-check the literal table value against an independent re-derivation.

    assert reference_distribution_factor ( v ) == pytest.approx ( expected_a, rel = 1e-9 )

    # Recover a from the kernel itself: choose r so the exponent -r^2/(2 v^2) == -1, i.e. r^2 = 2 v^2.

    radius = math.sqrt ( 2.0 ) * v
    value  = gaussian3d ( np.array ( [ radius ] ), np.array ( [ 0.0 ] ), np.array ( [ 0.0 ] ), 0.0, 0.0, 0.0, v )

    # value == a ** (-1) == 1 / a, so a == 1 / value.

    recovered_a = 1.0 / float ( value [ 0 ] )

    assert recovered_a == pytest.approx ( expected_a, rel = 1e-9 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_peak_at_centre_is_exactly_one
#
# Description:
#
#   Peak at centre == 1.0 EXACTLY (a**0 == 1, NOT a). At the bump centre the exponent is 0, so a**0 == 1.0 EXACTLY for
#   any v - never a. The centre is sampled at an off-origin point to prove the peak is anchored to the centre, not to
#   the grid origin. The equality must be exact (==), not approximate.
#
# Arguments:
#
#   v : Gaussian width (standard deviation) parameter.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( "v", [ 0.7, 1.0, 1.25, 3.0 ] )
def test_peak_at_centre_is_exactly_one ( v ):

    # Verify the kernel peak at the bump centre is exactly 1.0 (a**0), sampled off the grid origin.

    centre = ( -2.0, 1.5, 4.0 )
    value = gaussian3d (
        np.array ( [ centre [ 0 ] ] ),
        np.array ( [ centre [ 1 ] ] ),
        np.array ( [ centre [ 2 ] ] ),
        centre [ 0 ],
        centre [ 1 ],
        centre [ 2 ],
        v,
    )

    assert float ( value [ 0 ] ) == 1.0

    # Guard: the peak must NOT be the distribution factor a (the classic "uncorrected" expectation).

    assert float ( value [ 0 ] ) != reference_distribution_factor ( v )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_field_value_matches_reference_table
#
# Description:
#
#   Field value at r in {1,2,3} for v in {1.0, 1.25} (reference table; all SIX cases explicit). Every reference
#   field-value fixture must reproduce to rel tol <= 1e-9. Distance r is realised as an axis-aligned offset: the centre
#   sits at the origin and the sample point is (r, 0, 0). Because the kernel is isotropic, this is a valid stand-in for
#   any direction. The expected number is BOTH the literal table value and an independent exp-form re-derivation.
#
# Arguments:
#
#   v              : Gaussian width (standard deviation) parameter.
#   r              : Distance from the bump centre.
#   expected_value : Expected kernel value for the parametrised (v, r).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize (
    "v, r, expected_value",
    [
        ( 1.0, 1, 0.6316187777460648 ),
        ( 1.0, 2, 0.15915494309189537 ),
        ( 1.0, 3, 0.015999090542989494 ),
        ( 1.25, 1, 0.800391421412888 ),
        ( 1.25, 2, 0.4104022195746961 ),
        ( 1.25, 3, 0.13480991256693098 ),
    ],
)
def test_field_value_matches_reference_table ( v, r, expected_value ):

    # Verify each reference field-value fixture reproduces to rel tol <= 1e-9 via two independent computations.

    # Sample point at (r, 0, 0), centre at origin -> straight-line distance r.

    value = gaussian3d ( np.array ( [ float ( r ) ] ), np.array ( [ 0.0 ] ), np.array ( [ 0.0 ] ), 0.0, 0.0, 0.0, v )
    got   = float ( value [ 0 ] )

    # Literal reference-table value.

    assert got == pytest.approx ( expected_value, rel = 1e-9 )

    # Independent second computation via the exp(p * log a) identity, not the power form.

    assert got == pytest.approx ( reference_kernel_via_exp ( v, r ), rel = 1e-9 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_quirk_base_a_not_plain_or_normalised_gaussian
#
# Description:
#
#   QUIRK regression - the base-a value, NOT plain or normalised Gaussian. At v = 1, r = 1 the base-a kernel gives
#   0.6316187777460648. It MUST be distinct from the plain canonical Gaussian exp(-r^2 / (2 v^2)) = 0.6065306597126334,
#   and the normalised Gaussian a * exp(-r^2 / (2 v^2)) = 1.5203469..., both of which are computed here independently
#   for the contrast.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_quirk_base_a_not_plain_or_normalised_gaussian ():

    # Verify the base-a kernel value differs from both the plain and the normalised Gaussian forms.

    v = 1.0
    r = 1

    value = gaussian3d ( np.array ( [ float ( r ) ] ), np.array ( [ 0.0 ] ), np.array ( [ 0.0 ] ), 0.0, 0.0, 0.0, v )
    got   = float ( value [ 0 ] )

    # The required base-a value.

    assert got == pytest.approx ( 0.6316187777460648, rel = 1e-9 )

    # Independently computed contrast values (the two "fixes" the quirk must NOT collapse into).

    plain_gaussian      = math.exp ( -( r ** 2 ) / ( 2.0 * v ** 2 ) )
    normalised_gaussian = reference_distribution_factor ( v ) * plain_gaussian

    # Sanity-check the contrast constants against their known values.

    assert plain_gaussian == pytest.approx ( 0.6065306597126334, rel = 1e-12 )
    assert normalised_gaussian == pytest.approx ( 1.5203469010662807, rel = 1e-12 )

    # The kernel must equal the base-a form and differ clearly from both alternatives.

    assert not math.isclose ( got, plain_gaussian, rel_tol = 1e-6 )
    assert not math.isclose ( got, normalised_gaussian, rel_tol = 1e-6 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_superposition_is_elementwise_sum_of_bumps
#
# Description:
#
#   Superposition - sum_field equals element-wise sum of independently-computed bumps. GaussianField.sum_field over
#   separated centres must equal the element-wise sum of single bumps. The per-bump fields are computed INDEPENDENTLY by
#   direct gaussian3d calls on the same grid and added with numpy; no normalisation, max(), or clamping is permitted.
#   Centres are well separated, but the assertion is exact element-wise equality regardless.
#
# Arguments:
#
#   centers : List of (x, y, z) bump-centre coordinates to superpose.
#   v       : Gaussian width (standard deviation) parameter.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize (
    "centers, v",
    [
        ( [ ( 2.0, 0.0, 0.0 ), ( -2.0, 0.0, 0.0 ) ], 1.0 ),
        ( [ ( 3.0, 1.0, -1.0 ), ( -3.0, -2.0, 2.0 ), ( 0.0, 4.0, 1.0 ) ], 1.25 ),
    ],
)
def test_superposition_is_elementwise_sum_of_bumps ( centers, v ):

    # Verify sum_field over separated centres equals the element-wise sum of independently-computed bumps.

    grid  = SampleGrid ( -6.0, 6.0, 1.0 ).build ()
    field = GaussianField ( grid )

    # Implementation under test.

    summed = field.sum_field ( centers, v ).copy ()

    # Independent reference: add per-centre bumps with numpy directly.

    reference = np.zeros ( grid.dimensions, dtype = np.float64 )
    for cx, cy, cz in centers:
        reference = np.add ( reference, gaussian3d ( grid.x, grid.y, grid.z, cx, cy, cz, v ) )

    # Exact superposition - no normalisation means the two computations must agree to machine eps.

    assert np.allclose ( summed, reference, rtol = 0.0, atol = 1e-12 )

    # Overlap can exceed 1.0; assert the field is at least the per-centre peak (sanity, not clamped).

    assert float ( summed.max () ) >= 1.0


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_grid_point_counts
#
# Description:
#
#   Grid point counts (MATLAB colon-operator inclusive-endpoint semantics). Point count per axis must be
#   floor((max - min)/step) + 1, independently computed.
#
# Arguments:
#
#   minimum         : Lower bound of the axis span.
#   maximum         : Upper bound of the axis span.
#   step            : Sample spacing along the axis.
#   expected_points : Expected number of samples per axis.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize (
    "minimum, maximum, step, expected_points",
    [
        ( -8.0, 8.0, 2.0, 9 ),
        ( -8.0, 8.0, 1.0, 17 ),
        ( -8.0, 8.0, 0.75, 22 ),
        ( -6.0, 6.0, 0.25, 49 ),
    ],
)
def test_grid_point_counts ( minimum, maximum, step, expected_points ):

    # Verify the per-axis point count equals floor((max - min)/step) + 1.

    grid = SampleGrid ( minimum, maximum, step ).build ()

    # Independent expected count.

    independent_count = math.floor ( ( maximum - minimum ) / step ) + 1
    assert independent_count == expected_points

    # Implementation must agree on the per-axis count, the cached dimensions, and the axis vector.

    assert grid.points_per_axis == expected_points
    assert grid.dimensions == ( expected_points, expected_points, expected_points )
    assert grid.axis_coordinates.shape == ( expected_points, )
    assert grid.x.shape == ( expected_points, expected_points, expected_points )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_grid_last_sample_does_not_reach_maximum
#
# Description:
#
#   Last-sample inclusive-endpoint quirk. For step 0.75 over [-8, 8] the last sample is 7.75, NOT 8: when the span is
#   not an integer multiple of the step, the right endpoint is never reached.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_grid_last_sample_does_not_reach_maximum ():

    # Verify that an in-exact step leaves the last sample short of the right endpoint.

    grid = SampleGrid ( -8.0, 8.0, 0.75 ).build ()

    # Independent last-sample value: min + (points - 1) * step.

    expected_last = -8.0 + ( 22 - 1 ) * 0.75
    assert expected_last == pytest.approx ( 7.75, abs = 1e-12 )

    last_sample = float ( grid.axis_coordinates [ -1 ] )
    assert last_sample == pytest.approx ( 7.75, abs = 1e-12 )

    # The right endpoint 8.0 must NOT be reached.

    assert last_sample < 8.0
    assert last_sample != pytest.approx ( 8.0, abs = 1e-9 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_grid_last_sample_reaches_maximum_for_exact_step
#
# Description:
#
#   Contrast: step 2 over [-8, 8] DOES reach 8 exactly (9 points), confirming the endpoint rule.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_grid_last_sample_reaches_maximum_for_exact_step ():

    # Verify that an exact step reaches the right endpoint exactly.

    grid = SampleGrid ( -8.0, 8.0, 2.0 ).build ()

    assert float ( grid.axis_coordinates [ -1 ] ) == pytest.approx ( 8.0, abs = 1e-12 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_orientation_named_axis_x_plus_three
#
# Description:
#
#   Orientation / canonical-convention guard - single off-centre bump on a NAMED axis:
#
#   - Place a SINGLE bump at (x = +3, y = 0, z = 0) and confirm argmax lands at world (+3, 0, 0).
#   - The volume is indexed (nx, ny, nz) using the field's canonical 'ij' convention.
#   - Take argmax, unravel it over the (nx, ny, nz) shape, and map each index back to its world coordinate via the
#     shared axis-coordinate vector.
#   - A correct convention yields x ~ +3, y ~ 0, z ~ 0 - any axis swap or transpose would misplace the peak onto the
#     wrong axis and fail this guard.
#   - The peak value itself must be 1.0 (a**0) since the centre lies exactly on a grid node.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_orientation_named_axis_x_plus_three ():

    # Place a single bump at (+3, 0, 0) and confirm its argmax lands at world (+3, 0, 0).

    # Grid spanning [-6, 6] step 1.0 -> integer nodes, so x = +3, y = 0, z = 0 are all exact nodes.

    grid  = SampleGrid ( -6.0, 6.0, 1.0 ).build ()
    field = GaussianField ( grid )

    centre_x = 3.0
    centre_y = 0.0
    centre_z = 0.0

    volume = field.sum_field ( [ ( centre_x, centre_y, centre_z ) ], v = 1.0 )

    # Locate the brightest voxel in the (nx, ny, nz) volume.

    flat_index = int ( np.argmax ( volume ) )
    ix, iy, iz = np.unravel_index ( flat_index, volume.shape )

    # Map indices back to world coordinates via the shared axis vector (independent of field.py math).

    coordinates = grid.axis_coordinates
    world_x     = float ( coordinates [ ix ] )
    world_y     = float ( coordinates [ iy ] )
    world_z     = float ( coordinates [ iz ] )

    # Correct AXIS and coordinate: x must be +3, y and z must be 0.

    assert world_x == pytest.approx ( centre_x, abs = 1e-9 )
    assert world_y == pytest.approx ( centre_y, abs = 1e-9 )
    assert world_z == pytest.approx ( centre_z, abs = 1e-9 )

    # The on-node peak must be exactly 1.0 (a ** 0).

    assert float ( volume [ ix, iy, iz ] ) == 1.0


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_orientation_named_axis_y_plus_four
#
# Description:
#
#   Companion guard on a DIFFERENT named axis: bump at (0, +4, 0) must peak at world (0, +4, 0). Using a second,
#   asymmetric axis catches a swap that a single x-axis test might miss (e.g. an x<->y transpose would still pass an
#   x-only test if the bump were on a symmetric position).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_orientation_named_axis_y_plus_four ():

    # Place a single bump at (0, +4, 0) on a second asymmetric axis and confirm its argmax lands there.

    grid  = SampleGrid ( -6.0, 6.0, 1.0 ).build ()
    field = GaussianField ( grid )

    centre = ( 0.0, 4.0, 0.0 )
    volume = field.sum_field ( [ centre ], v = 1.0 )

    ix, iy, iz  = np.unravel_index ( int ( np.argmax ( volume ) ), volume.shape )
    coordinates = grid.axis_coordinates

    assert float ( coordinates [ ix ] ) == pytest.approx ( 0.0, abs = 1e-9 )
    assert float ( coordinates [ iy ] ) == pytest.approx ( 4.0, abs = 1e-9 )
    assert float ( coordinates [ iz ] ) == pytest.approx ( 0.0, abs = 1e-9 )

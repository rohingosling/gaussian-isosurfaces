#-----------------------------------------------------------------------------------------------------------------------
# Module:  test_isosurface.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Independent acceptance suite for gaussian_isosurfaces.isosurface, written by an INDEPENDENT VERIFIER. It exercises
#   the PUBLIC surface of isosurface.py (to_image_data, contour_field, marching_cubes_field, extract_isosurface,
#   ContourBackend) but derives every expected value from the Gaussian mathematics - never by copying numbers out of
#   the implementation's internals.
#
#   How the expectations are derived (there is no MATLAB oracle to compare against):
#
#     - The base-a kernel peaks at exactly 1.0 at a bump centre and decays isotropically, so the isovalue-0.5 surface
#       of a single v=1.25 bump is a SPHERE about the centre. Its radius is the distance r at which
#       a ** (-r^2 / (2 v^2)) == 0.5, namely r = v * sqrt( -2 * log_a(0.5) ), which for v = 1.25 works out to ~1.77
#       and for v = 1.0 to ~1.23. This radius fixes the metaball-fusion separations and the orientation tolerances
#       below; it is computed here in closed form, independently.
#     - Field non-emptiness is a pure consequence of the field exceeding 0.5 somewhere (the peak is 1.0).
#     - Backend agreement is a property of marching cubes itself (VTK flying-edges vs skimage lewiner): on the SAME
#       volume both must enclose the SAME region, so their bounding-box centroids must coincide.
#     - field.py fixes the axis convention ('ij' (nx,ny,nz) + ravel order='F'); the orientation guard asserts the
#       geometrically-correct world position of an off-centre bump on each named axis (correct axis AND correct sign),
#       independent of what isosurface.py does internally.
#
#   What is exercised here:
#
#     - VTK ImageData wrap + contour at isovalue; selectable skimage backend behind one signature.
#     - Cinematic first-frame grid: domain +/-8, band-1 coarse step 2.0.
#     - Swarm first-frame grid: domain +/-6, constant step 0.25.
#     - One test per isosurface behaviour (non-emptiness, backend agreement, fusion topology, orientation, ImageData
#       metadata, backend dispatch, default isovalue), parametrised where natural.
#
#   VTK ImageData.contour is a PURE DATA filter - NO Plotter, NO render, NO offscreen anywhere here.
#-----------------------------------------------------------------------------------------------------------------------

import math

import numpy as np
import pyvista as pv
import pytest

from gaussian_isosurfaces.field  import SampleGrid, GaussianField
from gaussian_isosurfaces.motion import cinematic_centers, swarm_centers
from gaussian_isosurfaces.isosurface import (
    to_image_data,
    contour_field,
    marching_cubes_field,
    extract_isosurface,
    ContourBackend,
)


#-----------------------------------------------------------------------------------------------------------------------
# Independent geometry helpers
#
# These derive the EXPECTED isosurface geometry from the base-a kernel directly, NOT from
# isosurface.py. The isovalue-0.5 surface of a single isotropic bump is a sphere whose radius is
# the per-axis distance at which the kernel crosses 0.5.
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: isovalue_radius
#
# Description:
#
#   Closed-form radius of the isovalue surface of one base-a bump of variance v. The kernel is a ** (-r^2 / (2 v^2))
#   with a = sqrt(2*pi)/v. Setting it equal to isovalue and solving for r gives:
#
#       a ** (-r^2 / (2 v^2)) = isovalue
#       (-r^2 / (2 v^2)) * ln a = ln isovalue
#       r = v * sqrt( -2 * ln(isovalue) / ln a )
#
#   For v = 1.25, isovalue 0.5 this is ~1.77; for v = 1.0 it is ~1.23.
#
# Arguments:
#
#   v        : Gaussian variance parameter.
#   isovalue : Contour level in (0, 1) (the kernel peak is 1.0).
#
# Returns:
#
#   The sphere radius (float) of the isovalue crossing about the bump centre.
#-----------------------------------------------------------------------------------------------------------------------

def isovalue_radius ( v, isovalue = 0.5 ):

    # Closed-form radius of the isovalue surface of one base-a bump of variance v.

    a = math.sqrt ( 2.0 * math.pi ) / v

    return v * math.sqrt ( -2.0 * math.log ( isovalue ) / math.log ( a ) )


#-----------------------------------------------------------------------------------------------------------------------
# Function: mesh_centroid
#
# Description:
#
#   Mean of the mesh vertex positions - a robust stand-in for the surface centroid.
#
# Arguments:
#
#   mesh : A pyvista.PolyData with at least one point.
#
# Returns:
#
#   A length-3 numpy.ndarray of the mean vertex coordinate.
#-----------------------------------------------------------------------------------------------------------------------

def mesh_centroid ( mesh ):

    # Mean of the mesh vertex positions - a robust stand-in for the surface centroid.

    return np.asarray ( mesh.points ).mean ( axis = 0 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: triangle_count
#
# Description:
#
#   Triangle count of a contour mesh, read from the cell count.
#
# Arguments:
#
#   mesh : A pyvista.PolyData.
#
# Returns:
#
#   Integer triangle / cell count (mesh.n_cells).
#-----------------------------------------------------------------------------------------------------------------------

def triangle_count ( mesh ):

    # Triangle count of a contour mesh, read from the cell count.

    return int ( mesh.n_cells )


#-----------------------------------------------------------------------------------------------------------------------
# Function: connected_component_count
#
# Description:
#
#   Number of connected components of a surface mesh, via pyvista connectivity region ids.
#
# Arguments:
#
#   mesh : A non-empty pyvista.PolyData.
#
# Returns:
#
#   Count of distinct RegionId labels after connectivity().
#-----------------------------------------------------------------------------------------------------------------------

def connected_component_count ( mesh ):

    # Number of connected components of a surface mesh, via pyvista connectivity region ids.

    labelled   = mesh.connectivity ()
    region_ids = np.asarray ( labelled [ 'RegionId' ] )

    return int ( len ( np.unique ( region_ids ) ) )


#-----------------------------------------------------------------------------------------------------------------------
# Independent radius sanity (closed form; pins the geometry the rest of the file relies on)
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_isovalue_radius_closed_form
#
# Description:
#
#   The closed-form isovalue-0.5 radius matches the fixture values (~1.77 for v=1.25, ~1.23 for v=1). This is a
#   pure-math self-check of the helper used to choose every separation / tolerance below; no isosurface.py call is
#   involved.
#
# Arguments:
#
#   v               : Gaussian variance parameter (parametrised).
#   expected_radius : Expected closed-form isovalue-0.5 radius (parametrised).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize (
    "v, expected_radius",
    [
        ( 1.25, 1.77 ),
        ( 1.0, 1.23 ),
    ],
)
def test_isovalue_radius_closed_form ( v, expected_radius ):

    # The closed-form isovalue-0.5 radius matches the fixture values (~1.77 for v=1.25, ~1.23 for v=1).

    assert isovalue_radius ( v, 0.5 ) == pytest.approx ( expected_radius, abs = 0.01 )


#-----------------------------------------------------------------------------------------------------------------------
# Non-empty first-frame scene fields + analytic companions
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_cinematic_first_frame_non_empty
#
# Description:
#
#   The cinematic first-frame field (domain +/-8, band-1 coarse step 2.0) contours to a NON-EMPTY surface at isovalue
#   0.5. The configuration matches the scene's first frame: 9^3 grid, the five cinematic centres at t_vec all zero with
#   the previous-frame stale read (previous_f3x) at its 0.0 first-frame value, variance v=1.25. The peak of the summed
#   field is >= 1.0 (every bump peaks at 1.0), so a 0.5 contour MUST exist. We require both points and triangles.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_cinematic_first_frame_non_empty ():

    # The cinematic first-frame field contours to a NON-EMPTY surface at isovalue 0.5.

    grid    = SampleGrid ( -8.0, 8.0, 2.0 ).build ()
    field   = GaussianField ( grid )
    centers = cinematic_centers ( [ 0, 0, 0, 0, 0 ], 0.0 ).centers
    volume  = field.sum_field ( centers, v = 1.25 )

    mesh = extract_isosurface ( volume, grid, 0.5 )

    assert mesh.n_points > 0
    assert triangle_count ( mesh ) > 0


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_swarm_first_frame_non_empty
#
# Description:
#
#   The swarm first-frame field (domain +/-6, constant step 0.25) contours to a NON-EMPTY surface at isovalue 0.5. The
#   configuration matches the scene's first frame: 49^3 grid, eight swarm centres at t_vec all zero, variance v=1.0. At
#   frame 1 every particle has x ~ 0 (correct, not a bug); the field still peaks at 1.0, so the 0.5 contour exists.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_swarm_first_frame_non_empty ():

    # The swarm first-frame field contours to a NON-EMPTY surface at isovalue 0.5.

    grid    = SampleGrid ( -6.0, 6.0, 0.25 ).build ()
    field   = GaussianField ( grid )
    centers = swarm_centers ( [ 0.0, 0.0, 0.0 ], 8 )
    volume  = field.sum_field ( centers, v = 1.0 )

    mesh = extract_isosurface ( volume, grid, 0.5 )

    assert mesh.n_points > 0
    assert triangle_count ( mesh ) > 0


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_analytic_companion_fields_non_empty
#
# Description:
#
#   Companion sanity: a single one-bump field and a two-bump field each contour to a non-empty mesh. These are simpler
#   than the scene fixtures and isolate the contour from the orbit math: the peak is 1.0 by construction, so the 0.5
#   surface must be present with triangles.
#
# Arguments:
#
#   centers : Bump centres for the field (parametrised: single analytic bump, then two well-separated bumps).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize (
    "centers",
    [
        [ ( 0.0, 0.0, 0.0 ) ],                         # single analytic bump.
        [ ( 1.5, 0.0, 0.0 ), ( -1.5, 0.0, 0.0 ) ],    # two well-separated bumps.
    ],
)
def test_analytic_companion_fields_non_empty ( centers ):

    # A single one-bump field and a two-bump field each contour to a non-empty mesh.

    grid   = SampleGrid ( -6.0, 6.0, 0.5 ).build ()
    field  = GaussianField ( grid )
    volume = field.sum_field ( centers, v = 1.25 )

    mesh = extract_isosurface ( volume, grid, 0.5 )

    assert mesh.n_points > 0
    assert triangle_count ( mesh ) > 0


#-----------------------------------------------------------------------------------------------------------------------
# Backend agreement (VTK flying-edges vs skimage lewiner on the SAME volume)
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_backend_agreement_on_same_volume
#
# Description:
#
#   The VTK and skimage backends agree on the SAME two-bump field at isovalue 0.5. Both must be non-empty; their
#   bounding-box / vertex centroids must coincide within ONE grid step (0.5 here - a deliberately coarse bound: the two
#   algorithms place vertices on the same voxel edges but interpolate slightly differently, and the surface is symmetric
#   so the true centroid is the origin for this symmetric field); and their triangle counts must agree within a factor
#   of ~2 (flying-edges and lewiner produce comparable but not identical triangulations of the same surface).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_backend_agreement_on_same_volume ():

    # The VTK and skimage backends agree on the SAME two-bump field at isovalue 0.5.

    grid   = SampleGrid ( -6.0, 6.0, 0.5 ).build ()
    field  = GaussianField ( grid )
    volume = field.sum_field ( [ ( 1.5, 0.0, 0.0 ), ( -1.5, 0.0, 0.0 ) ], v = 1.25 )

    vtk_mesh     = contour_field ( volume, grid, 0.5 )
    skimage_mesh = marching_cubes_field ( volume, grid, 0.5 )

    # Both backends must produce a real surface.

    assert vtk_mesh.n_points > 0
    assert skimage_mesh.n_points > 0
    assert triangle_count ( vtk_mesh ) > 0
    assert triangle_count ( skimage_mesh ) > 0

    # Centroids agree within one grid step (coarse, justified above).

    centroid_difference = np.abs ( mesh_centroid ( vtk_mesh ) - mesh_centroid ( skimage_mesh ) )
    assert float ( centroid_difference.max () ) <= grid.step

    # Triangle counts agree within a factor of ~2 (different but comparable triangulations).

    ratio = triangle_count ( vtk_mesh ) / triangle_count ( skimage_mesh )
    assert 0.5 <= ratio <= 2.0


#-----------------------------------------------------------------------------------------------------------------------
# Metaball fusion topology (component count strictly DROPS on fusion)
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_metaball_fusion_component_count_drops
#
# Description:
#
#   Two equal v=1.25 bumps: FAR apart -> 2 connected components; NEAR -> 1 (they fuse). Separation choice is driven by
#   the ~1.77 isovalue-0.5 radius (closed form above). At centres (+/-4, 0, 0) the spheres are clearly disjoint
#   (gap ~ 8 - 2*1.77 ~ 4.46 > 0), so 2 components. At centres (+/-0.75, 0, 0) the bumps overlap heavily and the
#   midpoint field rises above 0.5, so they fuse to 1 component. Both separations were confirmed by running. The
#   assertion is that the component count strictly DROPS (far == 2, near == 1) - a transpose/mirror cannot fake this
#   drop.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_metaball_fusion_component_count_drops ():

    # Two equal v=1.25 bumps: FAR apart -> 2 connected components; NEAR -> 1 (they fuse).

    grid = SampleGrid ( -8.0, 8.0, 0.25 ).build ()

    # FAR: two clearly-separate spheres.

    far_field  = GaussianField ( grid )
    far_volume = far_field.sum_field ( [ ( 4.0, 0.0, 0.0 ), ( -4.0, 0.0, 0.0 ) ], v = 1.25 )
    far_mesh   = extract_isosurface ( far_volume, grid, 0.5 )
    far_count  = connected_component_count ( far_mesh )

    # NEAR: heavily overlapping bumps that fuse.

    near_field  = GaussianField ( grid )
    near_volume = near_field.sum_field ( [ ( 0.75, 0.0, 0.0 ), ( -0.75, 0.0, 0.0 ) ], v = 1.25 )
    near_mesh   = extract_isosurface ( near_volume, grid, 0.5 )
    near_count  = connected_component_count ( near_mesh )

    assert far_count == 2
    assert near_count == 1
    assert near_count < far_count


#-----------------------------------------------------------------------------------------------------------------------
# ORIENTATION GUARD (catches axis swap / transpose / mirror / origin error)
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_orientation_guard_off_centre_bump
#
# Description:
#
#   A single off-centre v=1.25 bump must contour to a sphere whose centroid sits at the CORRECT axis AND the CORRECT
#   coordinate (+4, not -4), on a symmetric grid SampleGrid(-8, 8, 0.5). This is the critical guard: an axis swap,
#   transpose, mirror, or origin error would place the centroid on the wrong axis or at -4 instead of +4. We assert the
#   active-axis coordinate is ~ +4 (NOT -4) and the two inactive axes are ~ 0. Tolerance 0.3 is well under the grid step
#   interplay and the ~1.77 sphere radius, yet generous enough for marching-cubes vertex placement on a 0.5 grid.
#
# Arguments:
#
#   center      : Bump centre coordinate (parametrised across each axis).
#   active_axis : Index (0/1/2) of the axis the bump is displaced along (parametrised).
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize (
    "center, active_axis",
    [
        ( ( 4.0, 0.0, 0.0 ), 0 ),
        ( ( 0.0, 4.0, 0.0 ), 1 ),
        ( ( 0.0, 0.0, 4.0 ), 2 ),
    ],
)
def test_orientation_guard_off_centre_bump ( center, active_axis ):

    # A single off-centre v=1.25 bump must contour to a sphere whose centroid sits at the CORRECT axis and coordinate.

    grid   = SampleGrid ( -8.0, 8.0, 0.5 ).build ()
    field  = GaussianField ( grid )
    volume = field.sum_field ( [ center ], v = 1.25 )

    mesh     = extract_isosurface ( volume, grid, 0.5 )
    centroid = mesh_centroid ( mesh )

    assert mesh.n_points > 0

    # Active axis: centroid sits at +4 (explicitly POSITIVE - guards against an origin/mirror flip).

    assert centroid [ active_axis ] == pytest.approx ( 4.0, abs = 0.3 )
    assert centroid [ active_axis ] > 0.0
    assert not ( centroid [ active_axis ] == pytest.approx ( -4.0, abs = 0.3 ) )

    # The two inactive axes must be ~ 0 (the bump is centred there).

    for axis in range ( 3 ):

        if axis != active_axis:

            assert centroid [ axis ] == pytest.approx ( 0.0, abs = 0.3 )


#-----------------------------------------------------------------------------------------------------------------------
# to_image_data metadata, scalar round-trip, and shape-mismatch guard
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_to_image_data_metadata_and_roundtrip
#
# Description:
#
#   to_image_data returns a pyvista.ImageData whose dimensions / spacing / origin equal the grid's, and the attached
#   'field' scalar round-trips back to the original volume (reshape order='F'). The Fortran-order reshape is the
#   canonical inverse of the ImageData ravel: with axis 0 (X) fastest, f[i,j,k] is at flat index i + j*nx + k*nx*ny. An
#   off-centre, asymmetric bump is used so a transpose in the round-trip would not silently pass.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_to_image_data_metadata_and_roundtrip ():

    # to_image_data returns ImageData matching the grid metadata, with the 'field' scalar round-tripping (order='F').

    grid   = SampleGrid ( -6.0, 6.0, 0.5 ).build ()
    field  = GaussianField ( grid )
    volume = field.sum_field ( [ ( 1.0, 2.0, -1.0 ) ], v = 1.25 )

    image = to_image_data ( volume, grid )

    assert isinstance ( image, pv.ImageData )
    assert tuple ( image.dimensions ) == tuple ( grid.dimensions )
    assert tuple ( image.spacing ) == tuple ( grid.spacing )
    assert tuple ( image.origin ) == tuple ( grid.origin )

    # The field scalar must round-trip exactly via the canonical Fortran-order reshape.

    restored = np.asarray ( image.point_data [ 'field' ] ).reshape ( grid.dimensions, order = 'F' )
    assert np.array_equal ( restored, volume )

    # Spot-check a known interior voxel maps to its own world position (independent of the reshape):
    # voxel (i, j, k) -> world origin + (i, j, k) * step.

    i, j, k    = 3, 5, 7
    nx, ny, nz = grid.dimensions
    flat_index = i + j * nx + k * nx * ny
    assert float (
        np.asarray ( image.point_data [ 'field' ] ) [ flat_index ]
    ) == pytest.approx ( float ( volume [ i, j, k ] ), abs = 1e-12 )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_to_image_data_raises_on_shape_mismatch
#
# Description:
#
#   to_image_data raises ValueError when the volume shape disagrees with grid.dimensions. This is the axis-swap /
#   wrong-volume guard. A flattened volume and a too-small cube both violate the (nx, ny, nz) contract and must be
#   rejected, not silently corrupted into bad geometry.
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
#   ValueError : When the volume shape disagrees with grid.dimensions (the expected behaviour under test).
#-----------------------------------------------------------------------------------------------------------------------

def test_to_image_data_raises_on_shape_mismatch ():

    # to_image_data raises ValueError when the volume shape disagrees with grid.dimensions.

    grid   = SampleGrid ( -6.0, 6.0, 0.5 ).build ()
    field  = GaussianField ( grid )
    volume = field.sum_field ( [ ( 0.0, 0.0, 0.0 ) ], v = 1.25 )

    with pytest.raises ( ValueError ):
        to_image_data ( volume.reshape ( -1 ), grid )

    with pytest.raises ( ValueError ):
        to_image_data ( np.zeros ( ( 3, 3, 3 ), dtype = np.float64 ), grid )


#-----------------------------------------------------------------------------------------------------------------------
# extract_isosurface backend dispatch (enum + string; default == VTK)
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_extract_isosurface_dispatch_both_backends
#
# Description:
#
#   Both ContourBackend.VTK and ContourBackend.SKIMAGE yield non-empty surfaces for the same field, and the default (no
#   backend arg) equals the VTK path (also non-empty).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_extract_isosurface_dispatch_both_backends ():

    # Both backends yield non-empty surfaces, and the default equals the VTK path.

    grid   = SampleGrid ( -6.0, 6.0, 0.5 ).build ()
    field  = GaussianField ( grid )
    volume = field.sum_field ( [ ( 0.0, 0.0, 0.0 ) ], v = 1.25 )

    default_mesh = extract_isosurface ( volume, grid, 0.5 )
    vtk_mesh     = extract_isosurface ( volume, grid, 0.5, ContourBackend.VTK )
    skimage_mesh = extract_isosurface ( volume, grid, 0.5, ContourBackend.SKIMAGE )

    assert default_mesh.n_points > 0
    assert vtk_mesh.n_points > 0
    assert skimage_mesh.n_points > 0

    # The default backend is the VTK path: identical triangle count to the explicit VTK call.

    assert triangle_count ( default_mesh ) == triangle_count ( vtk_mesh )


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_extract_isosurface_accepts_string_backend
#
# Description:
#
#   A lowercase string backend ('vtk' / 'skimage') is accepted and dispatches to the same backends as the enum members
#   (via the ContourBackend(string) mapping).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_extract_isosurface_accepts_string_backend ():

    # A lowercase string backend ('vtk' / 'skimage') is accepted and dispatches to the same backends as the enum.

    grid   = SampleGrid ( -6.0, 6.0, 0.5 ).build ()
    field  = GaussianField ( grid )
    volume = field.sum_field ( [ ( 0.0, 0.0, 0.0 ) ], v = 1.25 )

    string_vtk     = extract_isosurface ( volume, grid, 0.5, 'vtk' )
    string_skimage = extract_isosurface ( volume, grid, 0.5, 'skimage' )

    assert string_vtk.n_points > 0
    assert string_skimage.n_points > 0

    # The string path matches the enum path triangle-for-triangle on the same backend.

    enum_vtk = extract_isosurface ( volume, grid, 0.5, ContourBackend.VTK )
    assert triangle_count ( string_vtk ) == triangle_count ( enum_vtk )


#-----------------------------------------------------------------------------------------------------------------------
# Default isovalue contract - 0.5 is the default everywhere (the visual contract)
#-----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
# Function: test_default_isovalue_is_half
#
# Description:
#
#   Omitting the isovalue uses 0.5 (the visual contract). The default-arg surface must equal the explicit 0.5 surface
#   for every public entry point, and differ from a clearly different level. Equality is asserted on the triangle count
#   of identical contours; the contrast uses isovalue 0.9, whose smaller sphere (radius ~ v*sqrt(-2*ln 0.9 / ln a))
#   yields a DIFFERENT, non-empty surface.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_default_isovalue_is_half ():

    # Omitting the isovalue uses 0.5 (the visual contract), equal to the explicit 0.5 surface per entry point.

    grid   = SampleGrid ( -6.0, 6.0, 0.5 ).build ()
    field  = GaussianField ( grid )
    volume = field.sum_field ( [ ( 0.0, 0.0, 0.0 ) ], v = 1.25 )

    # Default arg == explicit 0.5 for each entry point.

    assert triangle_count ( contour_field ( volume, grid ) ) == triangle_count ( contour_field ( volume, grid, 0.5 ) )
    assert triangle_count (
        marching_cubes_field ( volume, grid )
    ) == triangle_count ( marching_cubes_field ( volume, grid, 0.5 ) )
    assert triangle_count (
        extract_isosurface ( volume, grid )
    ) == triangle_count ( extract_isosurface ( volume, grid, 0.5 ) )

    # A different (still valid) level produces a different surface - 0.5 is not hard-coded to one level.

    surface_half = extract_isosurface ( volume, grid, 0.5 )
    surface_high = extract_isosurface ( volume, grid, 0.9 )
    assert surface_high.n_points > 0
    assert triangle_count ( surface_high ) != triangle_count ( surface_half )

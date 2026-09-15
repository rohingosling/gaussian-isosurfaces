#-----------------------------------------------------------------------------------------------------------------------
# Module:  isosurface.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Wrap a scalar volume as a VTK uniform grid and extract the contour. Two interchangeable backends sit behind one
#   signature:
#
#   - The default VTK / PyVista ImageData.contour([isovalue]).
#   - An alternate skimage.measure.marching_cubes used for verification and as a pure-Python fallback.
#
#   Both honour the isovalue 0.5 that fuses overlapping bumps into metaballs. Maps the MATLAB
#   isosurface(x,y,z,f,isovalue) + patch(...) pair.
#
#   Public surface:
#     to_image_data(volume, grid)                            - wrap volume + grid as ImageData.
#     contour_field(...)                                     - VTK / PyVista backend (default).
#     marching_cubes_field(...)                              - scikit-image backend.
#     ContourBackend enum { VTK, SKIMAGE }.
#     extract_isosurface(volume, grid, isovalue, backend)    - common entry point.
#
#   Index / axis order MUST be handled so the extracted mesh sits in true grid coordinates; a single canonical
#   convention is asserted by an orientation guard on a named axis.
#
#   Canonical axis convention (field.py establishes this; it is consumed here, not re-derived). The summed field volume
#   has shape (nx, ny, nz) = grid.dimensions with x on axis 0, y on axis 1, z on axis 2
#   (numpy.meshgrid(..., indexing='ij')). The reasoning:
#
#   - VTK ImageData stores point scalars with the i / X index fastest (flat index = i + j*nx + k*nx*ny).
#   - Raveling the array in Fortran order therefore makes axis 0 (X) vary fastest, landing f[i,j,k] on grid point
#     (i,j,k) at world position origin + (i,j,k) * spacing.
#   - So ravel(order='F') is the one correct order for the (nx, ny, nz) 'ij' layout.
#   - The scikit-image path instead returns verts already scaled by spacing and indexed from volume corner 0, so the
#     only fix-up is adding the grid origin: world = verts + origin.
#
#   This module is headless DATA only - ImageData.contour is a pure VTK data filter that needs no OpenGL / display /
#   Plotter. NO Plotter is created, nothing is rendered, and the renderer / scene modules are never imported.
#-----------------------------------------------------------------------------------------------------------------------

import enum

import numpy as np
import pyvista as pv


#-----------------------------------------------------------------------------------------------------------------------
# Class: ContourBackend
#
# Description:
#
#   Selector for the isosurface-extraction backend. The string member values ('vtk' / 'skimage') let a CLI / config
#   string map directly onto a member via ContourBackend(string), so callers can pass either a member or a lowercase
#   backend name.
#
# Attributes:
#
#   VTK     : Default VTK / PyVista ImageData.contour([isovalue]) backend.
#   SKIMAGE : scikit-image measure.marching_cubes backend (verification / fallback).
#-----------------------------------------------------------------------------------------------------------------------

class ContourBackend ( enum.Enum ):

    VTK     = 'vtk'
    SKIMAGE = 'skimage'


#-----------------------------------------------------------------------------------------------------------------------
# Function: to_image_data
#
# Description:
#
#   Wrap a (nx, ny, nz) scalar volume as a VTK uniform grid (pyvista.ImageData), taking the dimensions, spacing, and
#   origin straight from the SampleGrid. The field is attached as point data raveled in Fortran order so axis 0 (X)
#   varies fastest, matching VTK's i-fastest point ordering. Fortran order is REQUIRED here: it makes f[i,j,k] land on
#   grid point (i,j,k) at world position origin + (i,j,k) * spacing. A cheap shape guard catches any axis-swap
#   regression before it can silently corrupt the extracted geometry.
#
# Arguments:
#
#   volume : (nx, ny, nz) C-contiguous float64 field volume from GaussianField.sum_field; its shape MUST equal
#            grid.dimensions.
#   grid   : A built SampleGrid (build() already called) supplying dimensions / spacing / origin for the ImageData
#            metadata.
#
# Returns:
#
#   A pyvista.ImageData with the volume attached as point_data['field'].
#
# Raises:
#
#   ValueError : If volume.shape does not match grid.dimensions (axis-swap guard).
#-----------------------------------------------------------------------------------------------------------------------

def to_image_data ( volume, grid ):

    # Wrap a scalar volume + sample grid as a VTK uniform grid (pyvista.ImageData).

    # Orientation guard - the volume must already be in the canonical (nx, ny, nz) layout. A mismatch
    # almost always means an axis swap upstream, which would silently misplace the surface.

    if tuple ( volume.shape ) != tuple ( grid.dimensions ):

        raise ValueError (
            "volume shape %r does not match grid.dimensions %r; expected the canonical "
            "(nx, ny, nz) 'ij' layout from field.py" % ( tuple ( volume.shape ), tuple ( grid.dimensions ) )
        )

    # Build the uniform grid from the sample grid's cached metadata.

    image = pv.ImageData ( dimensions = grid.dimensions, spacing = grid.spacing, origin = grid.origin )

    # Attach the field in Fortran order so axis 0 (X) varies fastest, matching VTK point ordering.

    image.point_data [ 'field' ] = volume.ravel ( order = 'F' )

    # Return the wrapped grid to the caller.

    return image


#-----------------------------------------------------------------------------------------------------------------------
# Function: contour_field
#
# Description:
#
#   Default VTK / PyVista backend. Wrap the volume as ImageData via to_image_data, then run the pure-data contour filter
#   at the isovalue. No Plotter, no rendering - ImageData.contour is a data filter that needs no OpenGL context, so this
#   runs fully headless.
#
# Arguments:
#
#   volume   : (nx, ny, nz) field volume.
#   grid     : A built SampleGrid supplying the ImageData metadata.
#   isovalue : Contour level; defaults to 0.5, the project-wide level at which overlapping bumps fuse into metaballs.
#
# Returns:
#
#   A pyvista.PolyData triangle mesh; empty (zero points / cells) if the isovalue lies outside the volume's value range.
#-----------------------------------------------------------------------------------------------------------------------

def contour_field ( volume, grid, isovalue = 0.5 ):

    # Extract the isosurface with the default VTK / PyVista ImageData.contour backend.

    # Wrap as a VTK uniform grid, then run the pure-data contour filter at the isovalue.

    image = to_image_data ( volume, grid )

    # Return the contoured PolyData (may be empty if the isovalue is outside the volume range).

    return image.contour ( [ isovalue ], scalars = 'field' )


#-----------------------------------------------------------------------------------------------------------------------
# Function: marching_cubes_field
#
# Description:
#
#   scikit-image backend (verification / pure-Python fallback). Runs measure.marching_cubes on the raw (nx, ny, nz)
#   volume with the grid spacing, then:
#
#   - Shifts the returned verts by the grid origin into true world coordinates. The verts come back as
#     (axis0, axis1, axis2) * spacing == (X, Y, Z) index-scaled coordinates relative to volume corner 0, so
#     world = verts + grid.origin.
#   - Re-encodes the skimage faces array into VTK's flat [3, i0, i1, i2, 3, ...] form for pyvista.PolyData.
#   - Lazy-imports skimage (an OPTIONAL dependency) and re-raises a missing package as an ImportError with
#     installation context.
#   - Catches the ValueError marching_cubes raises when the isovalue is outside (volume.min(), volume.max()) and
#     returns it as an empty pyvista.PolyData instead.
#
# Arguments:
#
#   volume   : (nx, ny, nz) field volume.
#   grid     : A built SampleGrid supplying spacing and origin.
#   isovalue : Contour level; defaults to 0.5, the project-wide level at which overlapping bumps fuse into metaballs.
#
# Returns:
#
#   A pyvista.PolyData triangle mesh in true world coordinates; empty (zero points / cells) when the isovalue lies
#   outside the volume's value range.
#
# Raises:
#
#   ImportError : If scikit-image is not installed (optional verification / fallback backend).
#-----------------------------------------------------------------------------------------------------------------------

def marching_cubes_field ( volume, grid, isovalue = 0.5 ):

    # Extract the isosurface with the scikit-image measure.marching_cubes backend.

    # Lazy import - scikit-image is an optional verification / fallback dependency only.

    try:

        from skimage import measure

    except ImportError as import_error:

        raise ImportError (
            "the scikit-image marching_cubes backend requires scikit-image, which is not installed; "
            "install it (e.g. 'pip install scikit-image') or use ContourBackend.VTK instead"
        ) from import_error

    # Run marching cubes on the raw (nx, ny, nz) volume, scaled by the grid spacing. An isovalue
    # outside the value range yields an empty surface, signalled by skimage via ValueError.

    try:

        verts, faces, _normals, _values = measure.marching_cubes (
            volume,
            level   = isovalue,
            spacing = grid.spacing,
        )

    except ValueError:

        # Empty surface (isovalue outside the volume range) - return a uniform empty mesh, never raise.

        return pv.PolyData ()

    # Shift verts from volume-corner-relative coordinates into true world coordinates.

    world = verts + np.asarray ( grid.origin )

    # Re-encode skimage's (F, 3) faces into VTK's flat [3, i0, i1, i2, ...] PolyData face array.

    faces_pv = np.hstack (
        [ np.full ( ( len ( faces ), 1 ), 3, dtype = np.int64 ), faces.astype ( np.int64 ) ]
    ).ravel ()

    # Return the rebuilt PolyData triangle mesh.

    return pv.PolyData ( world, faces_pv )


#-----------------------------------------------------------------------------------------------------------------------
# Function: extract_isosurface
#
# Description:
#
#   Single common entry point over both backends, dispatching to contour_field (VTK, the default) or
#   marching_cubes_field (scikit-image). Key points:
#
#   - The backend may be given as a ContourBackend member OR as a case-insensitive string ('vtk' / 'skimage') for
#     CLI / config convenience.
#   - Both backends share this signature, so callers and the CLI can switch backends without changing call sites.
#   - The VTK backend (default) is fast and headless; the scikit-image backend is for verification and as a
#     pure-Python fallback. They agree on geometry up to mesh tessellation.
#
# Arguments:
#
#   volume   : (nx, ny, nz) field volume.
#   grid     : A built SampleGrid.
#   isovalue : Contour level; defaults to 0.5, the project-wide level at which overlapping bumps fuse into metaballs.
#   backend  : ContourBackend member or a case-insensitive string ('vtk' / 'skimage') selecting the backend (default
#              ContourBackend.VTK).
#
# Returns:
#
#   A pyvista.PolyData triangle mesh (may be empty if no surface exists at the isovalue).
#
# Raises:
#
#   ValueError : If backend is an unrecognised string / value.
#-----------------------------------------------------------------------------------------------------------------------

def extract_isosurface ( volume, grid, isovalue = 0.5, backend = ContourBackend.VTK ):

    # Extract an isosurface mesh, dispatching to the chosen backend (the single common entry point).

    # Coerce a string backend (e.g. from a CLI) into a ContourBackend member, case-insensitively.

    if isinstance ( backend, str ):

        try:

            backend = ContourBackend ( backend.lower () )

        except ValueError as value_error:

            valid = ', '.join ( repr ( member.value ) for member in ContourBackend )

            raise ValueError (
                "unrecognised contour backend %r; expected one of %s" % ( backend, valid )
            ) from value_error

    # Dispatch to the selected backend.

    if backend is ContourBackend.VTK:

        return contour_field ( volume, grid, isovalue )

    if backend is ContourBackend.SKIMAGE:

        return marching_cubes_field ( volume, grid, isovalue )

    # Anything else (e.g. an unrelated enum / object) is not a supported backend.

    raise ValueError (
        "unrecognised contour backend %r; expected a ContourBackend member or 'vtk' / 'skimage'" % ( backend, )
    )

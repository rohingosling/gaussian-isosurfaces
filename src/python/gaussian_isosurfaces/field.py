#-----------------------------------------------------------------------------------------------------------------------
# Module:  field.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Vectorised isotropic 3D Gaussian kernel and additive field superposition.
#
#   Reproduces the MATLAB Gaussian3D.m kernel EXACTLY, including the deliberate non-canonical
#   "base-a-not-e" form: with a = (1/v) * sqrt(2*pi) and dv = 2*v**2, the kernel is
#
#       Z = a ** ( ex + ey + ez )        # NOT a * exp ( ... )
#
#   This MUST NOT be "fixed" to a * exp(...) - doing so changes peak height and width and breaks
#   the isovalue-0.5 metaball matching (the CRITICAL property: every bump peaks at exactly 1.0).
#
#   Public surface:
#
#   - gaussian3d(x, y, z, cx, cy, cz, v) - the base-a kernel, fully vectorised over NumPy arrays.
#   - SampleGrid(minimum, maximum, step).build() - uniform cube grid with MATLAB colon-operator
#     endpoint semantics and one canonical axis convention end-to-end (grid -> field array ->
#     ImageData -> ravel).
#   - GaussianField(grid) with reset(), add_bump(...), and sum_field(centers, v).
#
#   This module is pure NumPy maths: NO pyvista / vtk import anywhere.
#-----------------------------------------------------------------------------------------------------------------------

import math

import numpy as np


#-----------------------------------------------------------------------------------------------------------------------
# Function: gaussian3d
#
# Description:
#
#   Evaluate a single isotropic 3D Gaussian bump on a grid using the base-a (NOT base-e) form,
#   reproducing the MATLAB Gaussian3D.m kernel exactly to machine precision. The base is the
#   distribution factor a = (1/v) * sqrt(2*pi), and the kernel raises that base to the (negative)
#   exponent - it is NOT a * exp(...). The kernel is:
#
#       dv = 2 * v**2                       # variance factor
#       a  = (1.0 / v) * sqrt(2*pi)         # distribution factor (a > 1 for the v values used)
#       ex = -(x - cx)**2 / dv
#       ey = -(y - cy)**2 / dv
#       ez = -(z - cz)**2 / dv
#       Z  = a ** (ex + ey + ez)            # base-a power form - REQUIRED, do not "fix" to a*exp(.)
#
#   At the bump centre the exponent is 0, so a ** 0 == 1.0 exactly: every bump peaks at 1.0
#   regardless of v. Because a > 1 for the variances used, the value decays monotonically toward 0
#   as distance from the centre grows.
#
# Arguments:
#
#   x  : Sample x coordinates (NumPy array; fully vectorised, no per-voxel loops).
#   y  : Sample y coordinates (NumPy array).
#   z  : Sample z coordinates (NumPy array).
#   cx : Bump centre x coordinate (scalar).
#   cy : Bump centre y coordinate (scalar).
#   cz : Bump centre z coordinate (scalar).
#   v  : Gaussian variance parameter; drives both the base a and the width dv.
#
# Returns:
#
#   NumPy array of the same broadcast shape as x, y, z holding the bump field values, peaking at 1.0
#   at the centre.
#-----------------------------------------------------------------------------------------------------------------------

def gaussian3d ( x, y, z, cx, cy, cz, v ):

    # Evaluate a single isotropic 3D Gaussian bump on a grid using the base-a (NOT base-e) form.

    # Variance and distribution factors (MATLAB: dv = 2*v^2; a = (1/v)*sqrt(2*pi)).

    dv = 2.0 * v ** 2
    a  = ( 1.0 / v ) * math.sqrt ( 2.0 * math.pi )

    # Squared per-axis displacements from the bump centre.

    dx = ( x - cx ) ** 2
    dy = ( y - cy ) ** 2
    dz = ( z - cz ) ** 2

    # Exponent substitutions (MATLAB ex/ey/ez): negated, scaled by the variance factor dv.

    ex = -dx / dv
    ey = -dy / dv
    ez = -dz / dv

    # Base-a power form - REQUIRED quirk. Peak at centre is a**0 == 1.0 exactly.

    return a ** ( ex + ey + ez )


#-----------------------------------------------------------------------------------------------------------------------
# Class: SampleGrid
#
# Description:
#
#   A uniform, axis-aligned cubic sample grid with MATLAB colon-operator endpoint semantics.
#
#   Construction parameters are the per-axis minimum, maximum, and step; all three axes share the
#   same span and step (the project's grids are cubes). build() materialises the coordinate vectors
#   and meshgrid arrays and caches the dimensions, spacing, and origin needed to wrap the field as a
#   VTK ImageData.
#
#   MATLAB colon endpoint semantics:
#
#   - The MATLAB expression minimum : step : maximum includes the right endpoint only when it is an
#     exact whole-step multiple from minimum. The point count is therefore:
#
#         points_per_axis = floor((maximum - minimum) / step) + 1
#
#   - The last sample is minimum + (points_per_axis - 1) * step, which may be strictly less than
#     maximum (e.g. step 0.75 over [-8, 8] gives 22 points and a last sample of 7.75, NOT 8).
#
#   Canonical axis convention:
#
#   - This class adopts ONE axis convention end-to-end and uses it everywhere downstream
#     (grid -> field array -> ImageData dimensions/spacing/origin -> ravel).
#   - The meshgrid arrays are built with numpy.meshgrid(..., indexing='ij') so that the field arrays
#     have shape (nx, ny, nz) with x varying along axis 0, y along axis 1, and z along axis 2.
#   - This (nx, ny, nz) C-order layout sidesteps MATLAB meshgrid's x-y swap (where row = y, col = x).
#   - Because the summed field is isotropic, the field VALUES are identical regardless of the
#     indexing choice; only the array layout differs, and 'ij' keeps the axis order trivially correct.
#
# Attributes:
#
#   (Populated by build().)
#
#   minimum          : Per-axis lower bound (also the ImageData origin component).
#   maximum          : Per-axis requested upper bound (may not be reached by whole steps).
#   step             : Per-axis sample spacing (also the ImageData spacing component).
#   points_per_axis  : Number of samples along each axis (floor((max-min)/step) + 1).
#   axis_coordinates : 1D NumPy array of the shared per-axis sample coordinates.
#   x                : (nx, ny, nz) meshgrid array of x coordinates (varies along axis 0).
#   y                : (nx, ny, nz) meshgrid array of y coordinates (varies along axis 1).
#   z                : (nx, ny, nz) meshgrid array of z coordinates (varies along axis 2).
#   dimensions       : (nx, ny, nz) tuple of per-axis point counts for ImageData.
#   spacing          : (step, step, step) tuple for ImageData.
#   origin           : (minimum, minimum, minimum) tuple for ImageData.
#-----------------------------------------------------------------------------------------------------------------------

class SampleGrid:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: __init__
    #
    # Description:
    #
    #   Configure the grid bounds and step. Call build() to materialise the arrays.
    #
    # Arguments:
    #
    #   minimum : Per-axis lower bound of the cube.
    #   maximum : Per-axis requested upper bound (whole-step inclusive endpoint).
    #   step    : Per-axis sample spacing.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def __init__ ( self, minimum, maximum, step ):

        # Configure the grid bounds and step.

        self.minimum = float ( minimum )
        self.maximum = float ( maximum )
        self.step    = float ( step )

        # Derived quantities - populated by build().

        self.points_per_axis  = 0
        self.axis_coordinates = None
        self.x                = None
        self.y                = None
        self.z                = None
        self.dimensions       = None
        self.spacing          = None
        self.origin           = None

    #-------------------------------------------------------------------------------------------------------------------
    # Function: build
    #
    # Description:
    #
    #   Materialise the coordinate vectors and meshgrid arrays and cache the ImageData metadata. Uses
    #   MATLAB colon endpoint semantics for the point count and indexing='ij' for the meshgrid so the
    #   arrays are (nx, ny, nz) with x on axis 0, y on axis 1, z on axis 2.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   self, so callers can write grid = SampleGrid(min, max, step).build().
    #-------------------------------------------------------------------------------------------------------------------

    def build ( self ):

        # Materialise the coordinate vectors and meshgrid arrays and cache the ImageData metadata.

        # MATLAB colon endpoint semantics: points = floor((max - min)/step) + 1.
        # The last sample is min + (points - 1)*step and may be strictly less than maximum.

        self.points_per_axis = int ( math.floor ( ( self.maximum - self.minimum ) / self.step ) ) + 1

        # Shared per-axis coordinate vector, anchored at minimum and advancing by whole steps.

        index_range           = np.arange ( self.points_per_axis, dtype = np.float64 )
        self.axis_coordinates = self.minimum + index_range * self.step

        # Meshgrid arrays in the canonical 'ij' convention -> shape (nx, ny, nz), x on axis 0.

        self.x, self.y, self.z = np.meshgrid (
            self.axis_coordinates,
            self.axis_coordinates,
            self.axis_coordinates,
            indexing = 'ij',
        )

        # ImageData metadata (dimensions, spacing, origin) cached for wrapping the field as a VTK ImageData.

        self.dimensions = ( self.points_per_axis, self.points_per_axis, self.points_per_axis )
        self.spacing    = ( self.step, self.step, self.step )
        self.origin     = ( self.minimum, self.minimum, self.minimum )

        # Return to caller.

        return self


#-----------------------------------------------------------------------------------------------------------------------
# Class: GaussianField
#
# Description:
#
#   Additive superposition of isotropic 3D Gaussian bumps over a fixed SampleGrid.
#
#   Holds a built SampleGrid and a (nx, ny, nz) C-contiguous float64 volume buffer. The
#   superposition is a plain additive sum of per-centre gaussian3d kernels with NO normalisation,
#   NO max(), and NO clamping; overlap regions may exceed 1.0.
#
#   The volume layout matches the grid's canonical 'ij' convention (x on axis 0, y on axis 1,
#   z on axis 2), so it can be wrapped directly as a VTK ImageData using the grid's cached
#   dimensions, spacing, and origin.
#
# Attributes:
#
#   grid   : The bound SampleGrid (build() already called).
#   volume : (nx, ny, nz) C-contiguous float64 volume buffer holding the accumulated field.
#-----------------------------------------------------------------------------------------------------------------------

class GaussianField:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: __init__
    #
    # Description:
    #
    #   Bind the field to a built SampleGrid and allocate a zeroed volume buffer.
    #
    # Arguments:
    #
    #   grid : A SampleGrid on which build() has already been called (so its meshgrid arrays and
    #          dimensions are available).
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def __init__ ( self, grid ):

        # Bind the field to a built SampleGrid and allocate a zeroed volume buffer.

        self.grid = grid

        # C-contiguous float64 volume buffer, shaped (nx, ny, nz) to match the grid layout.

        self.volume = np.zeros ( grid.dimensions, dtype = np.float64 )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: reset
    #
    # Description:
    #
    #   Zero the volume buffer in place, discarding any accumulated field.
    #
    # Arguments:
    #
    #   None.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def reset ( self ):

        # Zero the volume buffer in place, discarding any accumulated field.

        self.volume.fill ( 0.0 )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: add_bump
    #
    # Description:
    #
    #   Add one gaussian3d bump, evaluated on the grid, into the volume buffer.
    #
    # Arguments:
    #
    #   cx : Bump centre x coordinate.
    #   cy : Bump centre y coordinate.
    #   cz : Bump centre z coordinate.
    #   v  : Gaussian variance parameter for this bump.
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def add_bump ( self, cx, cy, cz, v ):

        # Add one gaussian3d bump, evaluated on the grid, into the volume buffer.

        # Pure additive accumulation - no normalisation, no clamping.

        self.volume += gaussian3d ( self.grid.x, self.grid.y, self.grid.z, cx, cy, cz, v )

    #-------------------------------------------------------------------------------------------------------------------
    # Function: sum_field
    #
    # Description:
    #
    #   Reset the volume, then add every centre in centers as a bump with variance v. This is the
    #   per-frame superposition: f = sum_n gaussian3d(...). It is a plain additive sum with no
    #   normalisation and no clamping, so overlap may exceed 1.0.
    #
    # Arguments:
    #
    #   centers : Iterable of (cx, cy, cz) centre triples.
    #   v       : Gaussian variance parameter applied to every centre.
    #
    # Returns:
    #
    #   The (nx, ny, nz) volume buffer (the live buffer, not a copy).
    #-------------------------------------------------------------------------------------------------------------------

    def sum_field ( self, centers, v ):

        # Reset the volume, then add every centre in centers as a bump with variance v.

        # Start from a clean field each frame; there is no cross-frame field accumulation.

        self.reset ()

        # Accumulate one bump per centre.

        for cx, cy, cz in centers:

            self.add_bump ( cx, cy, cz, v )

        # Return the accumulated volume to the caller.

        return self.volume

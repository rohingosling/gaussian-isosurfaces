#-----------------------------------------------------------------------------------------------------------------------
# Module:  __init__.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Animated Gaussian-field metaball isosurfaces (PyVista / VTK). Python port of the two MATLAB metaball animations:
#
#   - The 5-blob cinematic scene and the 8-particle ParameterRotate swarm.
#   - Both share a common Gaussian-field + isosurface core.
#   - Output goes to an interactive window and, optionally, to an MP4 recording.
#
#   The curated names below are re-exported at the package root so callers can
#   `from gaussian_isosurfaces import GaussianField, AppConfig, main` and friends. Consequences of that choice:
#
#   - Importing the package pulls in PyVista / VTK transitively (via the `renderer` / `isosurface` / `scenes`
#     re-exports), so any `import gaussian_isosurfaces` carries the full rendering stack.
#   - Code that only needs the pure math / config core can sidestep that weight by importing the individual leaf
#     modules (`field`, `config`) directly, which depend on neither PyVista nor VTK.
#-----------------------------------------------------------------------------------------------------------------------

from .field      import GaussianField
from .isosurface import contour_field, marching_cubes_field
from .renderer   import IsosurfaceRenderer
from .config     import AppConfig
from .scenes     import CinematicScene, SwarmScene
from .cli        import main

__version__ = "0.0.0"

__all__ = [
    "__version__",
    "GaussianField",
    "contour_field",
    "marching_cubes_field",
    "IsosurfaceRenderer",
    "AppConfig",
    "CinematicScene",
    "SwarmScene",
    "main",
]

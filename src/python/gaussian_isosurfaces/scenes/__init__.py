#-----------------------------------------------------------------------------------------------------------------------
# Module:  __init__.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   scenes - Animation drivers (BaseScene plus the two concrete scenes) and a name->class registry.
#
#   Both concrete scenes are thin subclasses of BaseScene that override only four hooks:
#
#   - centers(frame)         - positions of the Gaussian centres for this frame.
#   - style(frame)           - colour / opacity / lighting for this frame.
#   - variance(frame)        - per-centre Gaussian width for this frame.
#   - resolution_step(frame) - grid resolution for this frame.
#
#   So the divergence between the two animations is fully captured in those hooks; everything below the scene
#   layer (field, isosurface, renderer, frame loop) is shared.
#
#   Public surface:
#
#   - SCENES - dict[str, type[BaseScene]] registry used by the CLI --scene selector.
#   - Re-exports of BaseScene, CinematicScene, SwarmScene.
#-----------------------------------------------------------------------------------------------------------------------

from .base      import BaseScene
from .cinematic import CinematicScene
from .swarm     import SwarmScene

# Name -> class registry used by the CLI ``--scene`` selector. Maps each scene name to its BaseScene
# subclass: "cinematic" -> CinematicScene, "swarm" -> SwarmScene.

SCENES: dict = { "cinematic": CinematicScene, "swarm": SwarmScene }

__all__ = [ "SCENES", "BaseScene", "CinematicScene", "SwarmScene" ]

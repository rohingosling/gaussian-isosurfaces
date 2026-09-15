#-----------------------------------------------------------------------------------------------------------------------
# Module:  style.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Declarative per-frame visual style and the cinematic keyframe schedule.
#
#   Encodes the MATLAB kf0..kf5 if-block cascade as data. Each of the following is a piecewise function of frame index:
#
#   - Face and edge colour.
#   - Lighting.
#   - Camera view.
#   - Grid / axis visibility.
#   - The resolution step.
#
#   Two load-bearing quirks are preserved:
#
#   - The resolution schedule's kf4 off-by-one carry-over: frame 1000 renders at step 1 (17^3), frames 1001+ at
#     step 0.75.
#   - The style/resolution operator mismatch at kf4: the STYLE is already red / Phong at frame 1000 while the
#     RESOLUTION is still step 1. The two schedules MUST NOT be unified.
#
#   Public surface:
#
#   - StyleState(...)                 - resolved per-frame style.
#   - cinematic_keyframes(fps)        - keyframe-band data.
#   - resolve_style(frame, keyframes) - style for a given frame.
#   - swarm_style(wireframe, oblique) - single swarm style.
#-----------------------------------------------------------------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------------------------------------------------
# Module constants - schedule-driven colours and views.
#
# Scene-fixed colours (e.g. the green grid colour and the black background) live in config.py. Only colours that the
# keyframe schedule itself selects (the blue / red shaded faces and the white wireframe edge) belong here, because they
# are part of the resolved per-frame StyleState rather than a fixed scene property.
# ---------------------------------------------------------------------------------------------------------------------

# RGB triples in the 0..1 range, matching the MATLAB literals.

WIREFRAME_EDGE_COLOR = ( 1.0, 1.0, 1.0 )     # White edges in wireframe bands.
SHADED_FACE_BLUE     = ( 0.0, 0.0, 1.0 )     # Solid blue face (cinematic bands 3-4; swarm default).
SHADED_FACE_RED      = ( 1.0, 0.0, 0.0 )     # Solid red face (cinematic bands 6-7).

# Camera views as (azimuth, elevation) in degrees, measured from the MATLAB zero orientation.
# The oblique elevation literal is 45 / 2 == 22.5 exactly.

VIEW_FRONT   = ( 0.0, 0.0 )      # MATLAB view ( 0, 0 ).
VIEW_OBLIQUE = ( 45.0, 22.5 )    # MATLAB view ( 45, 45/2 ).

# Projection modes.

PROJECTION_PERSPECTIVE  = 'perspective'      # Cinematic scene.
PROJECTION_ORTHOGRAPHIC = 'orthographic'     # Swarm scene.


#-----------------------------------------------------------------------------------------------------------------------
# Class: StyleState
#
# Description:
#
#   Immutable, fully resolved visual state for a single rendered frame. Every attribute is the value the renderer must
#   (re)apply for the frame, because the MATLAB figure is cleared (clf) each iteration and the whole style is
#   re-applied from scratch.
#
# Attributes:
#
#   wireframe  : True renders the surface as a wireframe (MATLAB FaceColor 'none'); False renders a solid shaded face.
#   face_color : Solid face RGB in 0..1, or None in wireframe bands (no face colour).
#   edge_color : Edge RGB in 0..1 (white in wireframe bands), or None when edges are hidden.
#   lighting   : True for lit / Phong-shaded bands (MATLAB lighting phong + camlight); False for unlit bands (MATLAB
#                lighting none, no camlight).
#   view       : Camera (azimuth, elevation) in degrees from the MATLAB zero orientation.
#   grid       : True when the grid is shown (MATLAB grid on).
#   axis       : True when axis lines / bounds are shown (MATLAB axis on); False is the final cinematic band's axis off.
#   projection : 'perspective' (cinematic) or 'orthographic' (swarm).
#-----------------------------------------------------------------------------------------------------------------------

@dataclass ( frozen = True )
class StyleState:

    wireframe:  bool
    face_color: tuple [ float, float, float ] | None
    edge_color: tuple [ float, float, float ] | None
    lighting:   bool
    view:       tuple [ float, float ]
    grid:       bool
    axis:       bool
    projection: str


#-----------------------------------------------------------------------------------------------------------------------
# Class: CinematicKeyframes
#
# Description:
#
#   The six keyframe-band boundaries for the cinematic scene (1-based frame counter):
#
#   - Mirrors the MATLAB kf0 = fps*10 ... kf5 = fps*60 block in Gaussian3DAnimation.m.
#   - Drives both the render-style schedule (resolve_style) and the resolution schedule (cinematic_resolution_step).
#   - At the default fps = 20 the values are kf0 = 200, kf1 = 400, kf2 = 600, kf3 = 800, kf4 = 1000, kf5 = 1200.
#
# Attributes:
#
#   fps : Frames per second; the basis for every boundary.
#   kf0 : fps * 10 - low-to-high resolution transition.
#   kf1 : fps * 20 - wireframe-to-shaded transition.
#   kf2 : fps * 30 - front-to-oblique camera transition.
#   kf3 : fps * 40 - shaded-to-wireframe transition.
#   kf4 : fps * 50 - wireframe-to-shaded (red) transition.
#   kf5 : fps * 60 - end of timeline (axis turns off).
#-----------------------------------------------------------------------------------------------------------------------

@dataclass ( frozen = True )
class CinematicKeyframes:

    fps: int
    kf0: int
    kf1: int
    kf2: int
    kf3: int
    kf4: int
    kf5: int


#-----------------------------------------------------------------------------------------------------------------------
# Function: cinematic_keyframes
#
# Description:
#
#   Build the cinematic keyframe-band boundaries for a given frame rate. Reproduces the MATLAB
#   kf0 = fps*10; kf1 = fps*20; ...; kf5 = fps*60 block. The multipliers are 10, 20, 30, 40, 50, 60 (i.e. fps * 10*n
#   for band n), so each band is nominally 10 seconds long.
#
# Arguments:
#
#   fps : Frames per second; defaults to 20 (the cinematic basis). At fps = 20 the boundaries are 200, 400, 600, 800,
#         1000, 1200.
#
# Returns:
#
#   A frozen CinematicKeyframes holding fps and kf0..kf5.
#-----------------------------------------------------------------------------------------------------------------------

def cinematic_keyframes ( fps: int = 20 ) -> CinematicKeyframes:

    # Compute the six boundaries from the frame rate (1-based frame counter throughout).

    keyframes = CinematicKeyframes (
        fps = fps,
        kf0 = fps * 10,
        kf1 = fps * 20,
        kf2 = fps * 30,
        kf3 = fps * 40,
        kf4 = fps * 50,
        kf5 = fps * 60,
    )

    # Return to caller.

    return keyframes


#-----------------------------------------------------------------------------------------------------------------------
# Function: resolve_style
#
# Description:
#
#   Resolve the cinematic render style for a 1-based frame index. Implements the render-style schedule exactly,
#   including the REQUIRED operator mismatch at kf4:
#
#   - This schedule's kf4 band uses frame >= kf4, so at frame 1000 the style is already red / Phong.
#   - The resolution schedule (cinematic_resolution_step) still uses step 1 at frame 1000 (it uses frame > kf4).
#   - The two MUST NOT be unified.
#
#   The bands (face / edge / lighting / view / grid / axis), all with perspective projection:
#
#   | Frame range          | Style                                                        |
#   |----------------------|--------------------------------------------------------------|
#   | frame < kf0          | wireframe, white edge, lighting off, view (0,0),    axis on  |
#   | kf0 <= frame < kf1   | wireframe, white edge, lighting off, view (0,0),    axis on  |
#   | kf1 <= frame < kf2   | solid blue,            lighting on,  view (0,0),    axis on  |
#   | kf2 <= frame < kf3   | solid blue,            lighting on,  view (45,22.5),axis on  |
#   | kf3 <= frame < kf4   | wireframe, white edge, lighting off, view (45,22.5),axis on  |
#   | kf4 <= frame < kf5   | solid red,             lighting on,  view (45,22.5),axis on  |
#   | frame >= kf5         | solid red,             lighting on,  view (45,22.5),axis OFF |
#
# Arguments:
#
#   frame     : 1-based frame counter.
#   keyframes : The cinematic keyframe-band boundaries (from cinematic_keyframes).
#
# Returns:
#
#   The fully resolved StyleState for the frame.
#-----------------------------------------------------------------------------------------------------------------------

def resolve_style ( frame: int, keyframes: CinematicKeyframes ) -> StyleState:

    # Resolve the cinematic render style for a 1-based frame index.

    kf0 = keyframes.kf0
    kf1 = keyframes.kf1
    kf2 = keyframes.kf2
    kf3 = keyframes.kf3
    kf4 = keyframes.kf4
    kf5 = keyframes.kf5

    # Resolve the band as an ordered if-cascade. The ordering mirrors the MATLAB sequence; the final
    # ``frame >= kf5`` and the ``kf4 <= frame < kf5`` bands together cover every frame from kf4 onward,
    # so the ``frame >= kf4`` operator (not ``> kf4``) is what makes the style red / Phong at frame 1000.

    if frame < kf0:

        # Band 1 (1 .. kf0-1): coarse wireframe, front view.

        style = StyleState (
            wireframe  = True,
            face_color = None,
            edge_color = WIREFRAME_EDGE_COLOR,
            lighting   = False,
            view       = VIEW_FRONT,
            grid       = True,
            axis       = True,
            projection = PROJECTION_PERSPECTIVE,
        )

    elif frame < kf1:

        # Band 2 (kf0 .. kf1-1): medium wireframe, front view.

        style = StyleState (
            wireframe  = True,
            face_color = None,
            edge_color = WIREFRAME_EDGE_COLOR,
            lighting   = False,
            view       = VIEW_FRONT,
            grid       = True,
            axis       = True,
            projection = PROJECTION_PERSPECTIVE,
        )

    elif frame < kf2:

        # Band 3 (kf1 .. kf2-1): solid blue Phong, front view.

        style = StyleState (
            wireframe  = False,
            face_color = SHADED_FACE_BLUE,
            edge_color = None,
            lighting   = True,
            view       = VIEW_FRONT,
            grid       = True,
            axis       = True,
            projection = PROJECTION_PERSPECTIVE,
        )

    elif frame < kf3:

        # Band 4 (kf2 .. kf3-1): solid blue Phong, oblique view.

        style = StyleState (
            wireframe  = False,
            face_color = SHADED_FACE_BLUE,
            edge_color = None,
            lighting   = True,
            view       = VIEW_OBLIQUE,
            grid       = True,
            axis       = True,
            projection = PROJECTION_PERSPECTIVE,
        )

    elif frame < kf4:

        # Band 5 (kf3 .. kf4-1): wireframe, oblique view.

        style = StyleState (
            wireframe  = True,
            face_color = None,
            edge_color = WIREFRAME_EDGE_COLOR,
            lighting   = False,
            view       = VIEW_OBLIQUE,
            grid       = True,
            axis       = True,
            projection = PROJECTION_PERSPECTIVE,
        )

    elif frame < kf5:

        # Band 6 (kf4 .. kf5-1): solid red Phong, oblique view, axis still on.
        # The ``frame >= kf4`` reach (via this ``frame < kf5`` branch after the kf4 branch above) is the
        # operator that diverges from the resolution schedule at frame 1000 (style red, resolution step 1).

        style = StyleState (
            wireframe  = False,
            face_color = SHADED_FACE_RED,
            edge_color = None,
            lighting   = True,
            view       = VIEW_OBLIQUE,
            grid       = True,
            axis       = True,
            projection = PROJECTION_PERSPECTIVE,
        )

    else:

        # Band 7 (frame >= kf5): solid red Phong, oblique view, axis OFF.

        style = StyleState (
            wireframe  = False,
            face_color = SHADED_FACE_RED,
            edge_color = None,
            lighting   = True,
            view       = VIEW_OBLIQUE,
            grid       = True,
            axis       = False,
            projection = PROJECTION_PERSPECTIVE,
        )

    # Return to caller.

    return style


#-----------------------------------------------------------------------------------------------------------------------
# Function: cinematic_resolution_step
#
# Description:
#
#   Resolve the cinematic mesh resolution step for a 1-based frame index. Implements the resolution schedule,
#   faithfully reproducing the MATLAB sequential-if cascade and its REQUIRED off-by-one carry-over at kf4.
#
#   The MATLAB original is a series of independent if blocks (not elif) that each conditionally overwrite the
#   persistent variable i:
#
#       if ( frame < kf0 )                          i = 2;    end
#       if ( frame >= kf0 ) && ( frame < kf1 )      i = 1;    end
#       if ( frame >= kf1 ) && ( frame < kf3 )      i = 0.75; end   % spans to kf3 (400-799)
#       if ( frame >= kf3 ) && ( frame < kf4 )      i = 1;    end
#       if ( frame > kf4 )                          i = 0.75; end   % STRICTLY greater than kf4
#
#   Schedule:
#
#   | Frame range            | Step | Points/axis |
#   |------------------------|------|-------------|
#   | frame < kf0            | 2    | 9           |
#   | kf0 <= frame < kf1     | 1    | 17          |
#   | kf1 <= frame < kf3     | 0.75 | 22          |
#   | kf3 <= frame < kf4     | 1    | 17          |
#   | frame > kf4 (1001+)    | 0.75 | 22          |
#
#   REQUIRED off-by-one carry-over at frame == kf4 (1000):
#
#   - NO branch matches: the kf3 <= frame < kf4 band has ended (it uses < kf4) and the final band uses frame > kf4
#     (strictly greater), so neither fires.
#   - In MATLAB i therefore retains its previous value, which was 1 (from the kf3 <= frame < kf4 band).
#   - Frame 1000 thus renders at step 1 (17^3); frame 1001 at step 0.75.
#   - This function reproduces the carry-over by treating frame == kf4 as a 1 case explicitly (the value left behind
#     by the preceding band) - it does NOT force 0.75 at frame 1000.
#
#   The operator divergence from resolve_style is deliberate: at frame 1000 the STYLE schedule is already red / Phong
#   (it uses frame >= kf4) while this RESOLUTION schedule is still step 1 (it uses frame > kf4). The two schedules MUST
#   NOT be unified.
#
# Arguments:
#
#   frame : 1-based frame counter.
#   fps   : Frames per second; defaults to 20. Used to derive the keyframe boundaries.
#
# Returns:
#
#   The mesh resolution step (one of 2.0, 1.0, or 0.75).
#-----------------------------------------------------------------------------------------------------------------------

def cinematic_resolution_step ( frame: int, fps: int = 20 ) -> float:

    # Resolve the cinematic mesh resolution step for a 1-based frame index.

    keyframes = cinematic_keyframes ( fps )

    kf0 = keyframes.kf0
    kf1 = keyframes.kf1
    kf3 = keyframes.kf3
    kf4 = keyframes.kf4

    # Reproduce the MATLAB cascade as a sequence of conditional overwrites of ``step``. We initialise
    # ``step`` to the value that, in MATLAB, would persist from the preceding frame at the kf4 hole.
    # Because the bands below are mutually exclusive (except at the kf4 carry-over point), only the band
    # that matches assigns; at frame == kf4 none of the bands assigns and the carry-over value of 1
    # remains - exactly the MATLAB behaviour.

    step = 1.0     # Carry-over value for the frame == kf4 hole (left behind by the kf3 <= frame < kf4 band).

    if frame < kf0:
        step = 2.0
    if ( frame >= kf0 ) and ( frame < kf1 ):
        step = 1.0
    if ( frame >= kf1 ) and ( frame < kf3 ):
        step = 0.75
    if ( frame >= kf3 ) and ( frame < kf4 ):
        step = 1.0
    if frame > kf4:
        step = 0.75

    # Return to caller.

    return step


#-----------------------------------------------------------------------------------------------------------------------
# Function: swarm_style
#
# Description:
#
#   Resolve the single, non-scheduled render style for the 8-particle swarm scene:
#
#   - The swarm scene has no keyframe schedule: one style applies for the whole run.
#   - The style is selected only by the --wireframe and --oblique flags.
#   - It always uses orthographic projection, with grid and axis on throughout.
#
#   | Mode                  | Face       | Edge        | Lighting          |
#   |-----------------------|------------|-------------|-------------------|
#   | wireframe = False     | solid blue | none        | Phong + camlight  |
#   | wireframe = True      | none       | white       | off (no camlight) |
#
#   | View                  | Value      |
#   |-----------------------|------------|
#   | oblique = False       | (0, 0)     |
#   | oblique = True        | (45, 22.5) |
#
# Arguments:
#
#   wireframe : True for white wireframe + lighting off; False (default) for solid blue Phong.
#   oblique   : True for the oblique view (45, 22.5); False (default) for the front view (0, 0).
#
# Returns:
#
#   The resolved StyleState for the swarm scene.
#-----------------------------------------------------------------------------------------------------------------------

def swarm_style ( wireframe: bool = False, oblique: bool = False ) -> StyleState:

    # Resolve the single, non-scheduled render style for the 8-particle swarm scene.

    # Select the camera view from the oblique flag.

    view = VIEW_OBLIQUE if oblique else VIEW_FRONT

    # Select face / edge / lighting from the wireframe flag.

    if wireframe:

        # White wireframe, no face, lighting off (no camlight).

        style = StyleState (
            wireframe  = True,
            face_color = None,
            edge_color = WIREFRAME_EDGE_COLOR,
            lighting   = False,
            view       = view,
            grid       = True,
            axis       = True,
            projection = PROJECTION_ORTHOGRAPHIC,
        )

    else:

        # Solid blue face, no edge, Phong lighting (camlight).

        style = StyleState (
            wireframe  = False,
            face_color = SHADED_FACE_BLUE,
            edge_color = None,
            lighting   = True,
            view       = view,
            grid       = True,
            axis       = True,
            projection = PROJECTION_ORTHOGRAPHIC,
        )

    # Return to caller.

    return style

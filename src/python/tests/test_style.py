#-----------------------------------------------------------------------------------------------------------------------
# Module:  test_style.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Independent verification of the cinematic / swarm style schedules.
#
#   This test file is written by an INDEPENDENT VERIFIER who did not author style.py. It:
#
#   - Encodes the cinematic render-style schedule, resolution schedule, and swarm style tables AS DATA, re-derived
#     directly from the original MATLAB behaviour.
#   - Asserts that style.py matches at every band boundary and just inside each band.
#
#   The two load-bearing quirks under test:
#
#   - The kf4 operator mismatch: at frame 1000 the STYLE is red + Phong while the RESOLUTION is still step 1
#     (carry-over). The two schedules use different comparison operators at kf4 and must diverge.
#   - The resolution off-by-one carry-over: frame 1000 -> step 1 (NOT 0.75), frame 1001 -> step 0.75.
#-----------------------------------------------------------------------------------------------------------------------

from __future__ import annotations

import pytest

from gaussian_isosurfaces import style
from gaussian_isosurfaces.style import (
    cinematic_keyframes,
    cinematic_resolution_step,
    resolve_style,
    swarm_style,
)

# Independently re-derived expected constants (NOT imported from style.py).
#
# These literals are transcribed straight from the original MATLAB colour / view definitions, so the
# test does not depend on style.py's own module constants. If style.py and the reference behaviour
# disagree, these values stand and the test fails - which is the point of an independent verifier.

EXPECTED_WHITE_EDGE = ( 1.0, 1.0, 1.0 )    # Wireframe edge colour [1.0 1.0 1.0].
EXPECTED_BLUE_FACE  = ( 0.0, 0.0, 1.0 )    # Shaded face colour (blue) [0.0 0.0 1.0].
EXPECTED_RED_FACE   = ( 1.0, 0.0, 0.0 )    # Shaded face colour (red) [1.0 0.0 0.0].

EXPECTED_VIEW_FRONT   = ( 0.0, 0.0 )        # Front view: azimuth 0, elevation 0.
EXPECTED_VIEW_OBLIQUE = ( 45.0, 22.5 )      # Oblique view: azimuth 45, elevation 45/2 == 22.5.

EXPECTED_PROJECTION_PERSPECTIVE  = 'perspective'     # Cinematic animation uses perspective projection.
EXPECTED_PROJECTION_ORTHOGRAPHIC = 'orthographic'    # Swarm animation uses orthographic projection.


#-----------------------------------------------------------------------------------------------------------------------
# Function: expected_style_for_frame
#
# Description:
#
#   Re-derive the expected cinematic StyleState attributes for a 1-based frame. Part of the independent encoding of the
#   cinematic render-style schedule: each entry is an (expected) per-frame style as a plain dict, keyed by the band's
#   representative attributes. The schedule is keyed on the band boundaries at fps = 20: kf0 = 200, kf1 = 400,
#   kf2 = 600, kf3 = 800, kf4 = 1000, kf5 = 1200 (1-based frame counter).
#
#   This is a clean-room re-implementation derived from the original MATLAB behaviour, NOT a copy of style.py's cascade.
#   It intentionally uses the original comparison operators verbatim:
#
#   - Bands 1-6 use frame < kfN upper bounds.
#   - The kf4 band uses kf4 <= frame < kf5 (so frame 1000 is already red / Phong).
#   - The final band uses frame >= kf5 (axis turns off).
#
# Arguments:
#
#   frame : 1-based frame counter to resolve.
#
# Returns:
#
#   A dict with keys: wireframe, face_color, edge_color, lighting, view, grid, axis, projection.
#-----------------------------------------------------------------------------------------------------------------------

def expected_style_for_frame ( frame ):

    # Re-derive the expected cinematic StyleState attributes for a 1-based frame.

    keyframes = cinematic_keyframes ( 20 )
    kf0       = keyframes.kf0
    kf1       = keyframes.kf1
    kf2       = keyframes.kf2
    kf3       = keyframes.kf3
    kf4       = keyframes.kf4
    kf5       = keyframes.kf5

    # Common to every band: grid on, perspective projection (cinematic).

    common = {
        'grid': True,
        'projection': EXPECTED_PROJECTION_PERSPECTIVE,
    }

    if frame < kf0:

        # Band: frame < kf0 (1-199) - wireframe, white edge, lighting off, view (0,0).

        return { 'wireframe': True, 'face_color': None, 'edge_color': EXPECTED_WHITE_EDGE, 'lighting': False, 'view': EXPECTED_VIEW_FRONT, 'axis': True, **common }

    if frame < kf1:

        # Band: kf0 <= frame < kf1 (200-399) - wireframe, white edge, lighting off, view (0,0).

        return { 'wireframe': True, 'face_color': None, 'edge_color': EXPECTED_WHITE_EDGE, 'lighting': False, 'view': EXPECTED_VIEW_FRONT, 'axis': True, **common }

    if frame < kf2:

        # Band: kf1 <= frame < kf2 (400-599) - blue, no edge, Phong, view (0,0).

        return { 'wireframe': False, 'face_color': EXPECTED_BLUE_FACE, 'edge_color': None, 'lighting': True, 'view': EXPECTED_VIEW_FRONT, 'axis': True, **common }

    if frame < kf3:

        # Band: kf2 <= frame < kf3 (600-799) - blue, no edge, Phong, view (45,22.5).

        return { 'wireframe': False, 'face_color': EXPECTED_BLUE_FACE, 'edge_color': None, 'lighting': True, 'view': EXPECTED_VIEW_OBLIQUE, 'axis': True, **common }

    if frame < kf4:

        # Band: kf3 <= frame < kf4 (800-999) - wireframe, white edge, lighting off, view (45,22.5).

        return { 'wireframe': True, 'face_color': None, 'edge_color': EXPECTED_WHITE_EDGE, 'lighting': False, 'view': EXPECTED_VIEW_OBLIQUE, 'axis': True, **common }

    if frame < kf5:

        # Band: kf4 <= frame < kf5 (1000-1199) - red, no edge, Phong, view (45,22.5), axis on.
        # NOTE the operator: kf4 <= frame (not frame > kf4), so frame 1000 IS red / Phong here.

        return { 'wireframe': False, 'face_color': EXPECTED_RED_FACE, 'edge_color': None, 'lighting': True, 'view': EXPECTED_VIEW_OBLIQUE, 'axis': True, **common }

    # Band: frame >= kf5 (1200+) - red, no edge, Phong, view (45,22.5), axis OFF.

    return { 'wireframe': False, 'face_color': EXPECTED_RED_FACE, 'edge_color': None, 'lighting': True, 'view': EXPECTED_VIEW_OBLIQUE, 'axis': False, **common }


#-----------------------------------------------------------------------------------------------------------------------
# Function: expected_resolution_for_frame
#
# Description:
#
#   Re-derive the expected cinematic resolution step for a 1-based frame. Independent encoding of the resolution
#   schedule (with the kf4 carry-over quirk).
#
#   Clean-room re-implementation of the MATLAB independent-if cascade:
#       if frame < kf0:                       step = 2
#       if kf0 <= frame < kf1:                step = 1
#       if kf1 <= frame < kf3:                step = 0.75   (spans 400-799)
#       if kf3 <= frame < kf4:                step = 1
#       if frame > kf4:                       step = 0.75   (STRICTLY greater)
#
#   At frame == kf4 (1000) NO branch fires, so the carry-over value of 1 (from the kf3 <= frame < kf4 band) persists.
#   This function reproduces that by seeding step = 1.0 and only overwriting on a match.
#
# Arguments:
#
#   frame : 1-based frame counter to resolve.
#
# Returns:
#
#   The expected resolution step (float) for the given frame.
#-----------------------------------------------------------------------------------------------------------------------

def expected_resolution_for_frame ( frame ):

    # Re-derive the expected cinematic resolution step for a 1-based frame.

    keyframes = cinematic_keyframes ( 20 )
    kf0       = keyframes.kf0
    kf1       = keyframes.kf1
    kf3       = keyframes.kf3
    kf4       = keyframes.kf4

    step = 1.0    # Carry-over seed for the frame == kf4 hole.

    if frame < kf0:
        step = 2.0
    if ( kf0 <= frame ) and ( frame < kf1 ):
        step = 1.0
    if ( kf1 <= frame ) and ( frame < kf3 ):
        step = 0.75
    if ( kf3 <= frame ) and ( frame < kf4 ):
        step = 1.0
    if frame > kf4:
        step = 0.75

    return step


#-----------------------------------------------------------------------------------------------------------------------
# Function: style_state_as_dict
#
# Description:
#
#   Projects a StyleState dataclass to a plain dict for value-by-value comparison against the expected dict.
#
# Arguments:
#
#   state : StyleState dataclass instance to project.
#
# Returns:
#
#   A plain dict of the state's wireframe, face_color, edge_color, lighting, view, grid, axis, and projection values.
#-----------------------------------------------------------------------------------------------------------------------

def style_state_as_dict ( state ):

    # Project a StyleState dataclass to a plain dict for value-by-value comparison against the expected dict.

    return {
        'wireframe': state.wireframe,
        'face_color': tuple ( state.face_color ) if state.face_color is not None else None,
        'edge_color': tuple ( state.edge_color ) if state.edge_color is not None else None,
        'lighting': state.lighting,
        'view': tuple ( state.view ),
        'grid': state.grid,
        'axis': state.axis,
        'projection': state.projection,
    }

# The frames under test: every band boundary frame plus just-inside-each-band sentinels.

BAND_BOUNDARY_FRAMES = [
    1, 199, 200, 399, 400, 599, 600, 799, 800, 999, 1000, 1001, 1199, 1200, 1201,
]


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_resolve_style_matches_spec_at_band_boundaries
#
# Description:
#
#   Tests resolve_style at every boundary frame: resolve_style MUST match the independently re-derived render-style
#   table at every test frame.
#
# Arguments:
#
#   frame : Parametrized boundary frame under test.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( 'frame', BAND_BOUNDARY_FRAMES )
def test_resolve_style_matches_spec_at_band_boundaries ( frame ):

    # resolve_style MUST match the independently re-derived render-style table at every test frame.

    keyframes = cinematic_keyframes ( 20 )
    actual    = style_state_as_dict ( resolve_style ( frame, keyframes ) )
    expected  = expected_style_for_frame ( frame )

    assert actual == expected, f"frame {frame}: style mismatch\n  actual   = {actual}\n  expected = {expected}"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_resolve_style_individual_attributes
#
# Description:
#
#   Assert each individual style attribute (face_color / wireframe / edge_color / lighting / view / axis) at every
#   boundary frame. This duplicates the dict comparison but pins the blame to a single attribute when one diverges.
#
# Arguments:
#
#   frame : Parametrized boundary frame under test.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( 'frame', BAND_BOUNDARY_FRAMES )
def test_resolve_style_individual_attributes ( frame ):

    # Assert each individual style attribute at every boundary frame, pinning blame to a single attribute on divergence.

    keyframes = cinematic_keyframes ( 20 )
    state     = resolve_style ( frame, keyframes )
    expected  = expected_style_for_frame ( frame )

    assert state.wireframe == expected [ 'wireframe' ], f"frame {frame}: wireframe"
    assert ( tuple ( state.face_color ) if state.face_color is not None else None ) == expected [ 'face_color' ], f"frame {frame}: face_color"
    assert ( tuple ( state.edge_color ) if state.edge_color is not None else None ) == expected [ 'edge_color' ], f"frame {frame}: edge_color"
    assert state.lighting == expected [ 'lighting' ], f"frame {frame}: lighting"
    assert tuple ( state.view ) == expected [ 'view' ], f"frame {frame}: view"
    assert state.axis == expected [ 'axis' ], f"frame {frame}: axis"
    assert state.grid == expected [ 'grid' ], f"frame {frame}: grid"
    assert state.projection == EXPECTED_PROJECTION_PERSPECTIVE, f"frame {frame}: projection"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_axis_turns_off_only_at_final_band
#
# Description:
#
#   Axis is ON for every band except the final frame >= kf5 band (1200+), where it is OFF. Confirm the transition
#   precisely at the boundary (1199 on, 1200 off).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_axis_turns_off_only_at_final_band ():

    # Confirm axis is ON for every band except the final frame >= kf5 band, transitioning precisely at the boundary.

    keyframes = cinematic_keyframes ( 20 )

    assert resolve_style ( 1199, keyframes ).axis is True, "frame 1199 (band 6) must keep axis ON"
    assert resolve_style ( 1200, keyframes ).axis is False, "frame 1200 (band 7) must turn axis OFF"
    assert resolve_style ( 1201, keyframes ).axis is False, "frame 1201 (band 7) must keep axis OFF"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_kf4_style_is_red_phong_at_frame_1000
#
# Description:
#
#   Tests the kf4 operator-mismatch quirk - frame 1000 STYLE is red + Phong. The style band uses kf4 <= frame < kf5, so
#   it is active at frame 1000: the face is red (1,0,0) and lighting is on (Phong). Assert this explicitly.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_kf4_style_is_red_phong_at_frame_1000 ():

    # At frame 1000 the style band kf4 <= frame < kf5 is active, so the face is red (1,0,0) and lighting is on (Phong).

    keyframes = cinematic_keyframes ( 20 )
    state     = resolve_style ( 1000, keyframes )

    assert tuple ( state.face_color ) == ( 1.0, 0.0, 0.0 ), "frame 1000 face_color must be red (1,0,0)"
    assert state.lighting is True, "frame 1000 lighting must be True (Phong)"
    assert state.wireframe is False, "frame 1000 must be solid (not wireframe)"
    assert state.edge_color is None, "frame 1000 must have no edge colour"
    assert tuple ( state.view ) == ( 45.0, 22.5 ), "frame 1000 view must be oblique (45,22.5)"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_cinematic_resolution_step_cases
#
# Description:
#
#   Tests cinematic_resolution_step at every boundary, including the carry-over quirk: cinematic_resolution_step MUST
#   match the resolution schedule at each listed frame.
#
# Arguments:
#
#   frame         : Parametrized frame under test.
#   expected_step : Expected resolution step for that frame.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

RESOLUTION_CASES = [
    ( 1, 2.0 ),
    ( 199, 2.0 ),
    ( 200, 1.0 ),
    ( 399, 1.0 ),
    ( 400, 0.75 ),
    ( 799, 0.75 ),
    ( 800, 1.0 ),
    ( 999, 1.0 ),
    ( 1000, 1.0 ),     # CARRY-OVER quirk: NOT 0.75 (resolution off-by-one).
    ( 1001, 0.75 ),
    ( 1200, 0.75 ),
]


@pytest.mark.parametrize ( 'frame, expected_step', RESOLUTION_CASES )
def test_cinematic_resolution_step_cases ( frame, expected_step ):

    # cinematic_resolution_step MUST match the resolution schedule at each listed frame.

    actual_step = cinematic_resolution_step ( frame )

    assert actual_step == expected_step, f"frame {frame}: expected step {expected_step}, got {actual_step}"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_cinematic_resolution_step_matches_independent_derivation
#
# Description:
#
#   Cross-check cinematic_resolution_step against the independent expected_resolution_for_frame re-implementation of the
#   MATLAB cascade, at all boundary frames.
#
# Arguments:
#
#   frame : Parametrized boundary frame under test.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize ( 'frame', BAND_BOUNDARY_FRAMES )
def test_cinematic_resolution_step_matches_independent_derivation ( frame ):

    # Cross-check cinematic_resolution_step against the independent re-implementation of the MATLAB cascade.

    actual_step   = cinematic_resolution_step ( frame )
    expected_step = expected_resolution_for_frame ( frame )

    assert actual_step == expected_step, f"frame {frame}: resolution mismatch (got {actual_step}, expected {expected_step})"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_resolution_carry_over_at_frame_1000
#
# Description:
#
#   REQUIRED off-by-one carry-over: frame 1000 retains step 1 (the value left by the kf3 <= frame < kf4 band) because
#   neither frame < kf4 nor frame > kf4 fires; frame 1001 is the first to take step 0.75.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_resolution_carry_over_at_frame_1000 ():

    # Frame 1000 retains step 1 (no branch fires), and frame 1001 is the first to take step 0.75.

    assert cinematic_resolution_step ( 999 ) == 1.0, "frame 999 must be step 1"
    assert cinematic_resolution_step ( 1000 ) == 1.0, "frame 1000 must CARRY OVER step 1 (not 0.75)"
    assert cinematic_resolution_step ( 1001 ) == 0.75, "frame 1001 must be step 0.75"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_frame_1000_style_resolution_divergence
#
# Description:
#
#   Tests the frame-1000 style / resolution DIVERGENCE in a single assertion site. The operator-mismatch quirk made
#   concrete: at the SAME frame (1000) the style schedule is already red / Phong (kf4 <= frame) while the resolution
#   schedule is still step 1 (frame > kf4 not yet true). The two schedules must NOT be unified.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_frame_1000_style_resolution_divergence ():

    # At the same frame (1000) the style schedule is already red / Phong while the resolution schedule is still step 1.

    keyframes = cinematic_keyframes ( 20 )
    state     = resolve_style ( 1000, keyframes )
    step      = cinematic_resolution_step ( 1000 )

    # Style side: red + Phong.

    assert tuple ( state.face_color ) == ( 1.0, 0.0, 0.0 ), "frame 1000 STYLE must be red"
    assert state.lighting is True, "frame 1000 STYLE must be Phong (lit)"

    # Resolution side: still step 1 (carry-over), NOT 0.75.

    assert step == 1.0, "frame 1000 RESOLUTION must still be step 1 (carry-over), proving divergence"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_swarm_style_default_is_blue_phong_orthographic_front
#
# Description:
#
#   Tests swarm_style default: wireframe = False, oblique = False -> solid blue, Phong lit, view (0,0), orthographic
#   projection, no edge.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_swarm_style_default_is_blue_phong_orthographic_front ():

    # Default swarm style (wireframe False, oblique False) is solid blue, Phong lit, front view, orthographic, no edge.

    state = swarm_style ()

    assert state.wireframe is False, "default swarm must be solid"
    assert tuple ( state.face_color ) == ( 0.0, 0.0, 1.0 ), "default swarm face must be blue"
    assert state.edge_color is None, "default swarm must have no edge colour"
    assert state.lighting is True, "default swarm must be Phong (lit)"
    assert tuple ( state.view ) == ( 0.0, 0.0 ), "default swarm view must be front (0,0)"
    assert state.projection == EXPECTED_PROJECTION_ORTHOGRAPHIC, "swarm must use orthographic projection"
    assert state.grid is True, "swarm grid must be on"
    assert state.axis is True, "swarm axis must be on"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_swarm_style_wireframe_is_white_edge_lighting_off
#
# Description:
#
#   Tests swarm_style wireframe: wireframe = True -> wireframe, white edge (1,1,1), no face, lighting off; still
#   orthographic. View follows the oblique flag (here default front).
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_swarm_style_wireframe_is_white_edge_lighting_off ():

    # Wireframe swarm style (wireframe True) is wireframe, white edge, no face, lighting off, still orthographic.

    state = swarm_style ( wireframe = True )

    assert state.wireframe is True, "wireframe swarm must be wireframe"
    assert state.face_color is None, "wireframe swarm must have no face colour"
    assert tuple ( state.edge_color ) == ( 1.0, 1.0, 1.0 ), "wireframe swarm edge must be white"
    assert state.lighting is False, "wireframe swarm lighting must be off"
    assert state.projection == EXPECTED_PROJECTION_ORTHOGRAPHIC, "swarm must stay orthographic"
    assert tuple ( state.view ) == ( 0.0, 0.0 ), "wireframe swarm (no oblique) view must be front"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_swarm_style_oblique_sets_view
#
# Description:
#
#   Tests swarm_style oblique: oblique = True -> view (45, 22.5); other attributes follow the wireframe flag.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_swarm_style_oblique_sets_view ():

    # Oblique swarm style (oblique True) sets view (45, 22.5); other attributes follow the wireframe flag.

    state = swarm_style ( oblique = True )

    assert tuple ( state.view ) == ( 45.0, 22.5 ), "oblique swarm view must be (45, 22.5)"

    # Default face/lighting still apply with oblique-only (solid blue Phong).

    assert state.wireframe is False, "oblique-only swarm must remain solid"
    assert tuple ( state.face_color ) == ( 0.0, 0.0, 1.0 ), "oblique-only swarm face must be blue"
    assert state.lighting is True, "oblique-only swarm must be Phong (lit)"


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_swarm_style_wireframe_and_oblique_combined
#
# Description:
#
#   Tests swarm_style with both flags combined -> white wireframe, lighting off, view (45, 22.5), orthographic.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_swarm_style_wireframe_and_oblique_combined ():

    # Combining flags yields white wireframe, lighting off, view (45, 22.5), orthographic.

    state = swarm_style ( wireframe = True, oblique = True )

    assert state.wireframe is True
    assert state.face_color is None
    assert tuple ( state.edge_color ) == ( 1.0, 1.0, 1.0 )
    assert state.lighting is False
    assert tuple ( state.view ) == ( 45.0, 22.5 )
    assert state.projection == EXPECTED_PROJECTION_ORTHOGRAPHIC


#-----------------------------------------------------------------------------------------------------------------------
# Function: test_style_module_has_no_render_backend_imports
#
# Description:
#
#   Guard: the style module is pure math/data and must not import pyvista / vtk. Confirm neither backend is pulled in
#   (directly or transitively) by importing the style module ITSELF.
#
#   The check runs in a FRESH subprocess rather than inspecting this process's sys.modules, because:
#
#   - Once any render-using test (e.g. the isosurface tests) is collected into the same pytest session, pyvista is
#     legitimately present in the shared sys.modules, so a global check would be order-dependent and falsely fail.
#   - A clean interpreter isolates the question to "does importing style.py pull in a backend?".
#
#   The probe loads style.py DIRECTLY from its file path via importlib.util rather than as
#   import gaussian_isosurfaces.style, because:
#
#   - The package __init__ deliberately re-exports the renderer / isosurface / scenes (its curated public surface), so
#     import gaussian_isosurfaces now DOES pull in pyvista, and import gaussian_isosurfaces.style would run that
#     __init__ first.
#   - Loading the module file directly bypasses the package re-exports and keeps this guard pinned to its true subject:
#     the purity of style.py's own import graph.
#
# Arguments:
#
#   None.
#
# Returns:
#
#   None.
#-----------------------------------------------------------------------------------------------------------------------

def test_style_module_has_no_render_backend_imports ():

    # Confirm importing style.py pulls in neither pyvista nor vtk, checked in a fresh subprocess to avoid session-order
    # effects.

    import subprocess
    import sys

    probe = (
        "import sys\n"
        "import importlib.util\n"
        "import pathlib\n"
        "style_path = pathlib.Path ( %r ).parent.parent / 'gaussian_isosurfaces' / 'style.py'\n"
        "spec = importlib.util.spec_from_file_location ( 'style_isolated', style_path )\n"
        "module = importlib.util.module_from_spec ( spec )\n"

        # Register before exec so style.py's dataclasses can resolve their stringised (PEP 563)
        # field annotations via sys.modules[ module.__name__ ].__dict__ during class creation.

        "sys.modules [ spec.name ] = module\n"
        "spec.loader.exec_module ( module )\n"
        "leaked = [ name for name in ( 'pyvista', 'vtk' ) if name in sys.modules ]\n"
        "raise SystemExit ( 'leaked: ' + repr ( leaked ) if leaked else 0 )\n"
    ) % ( __file__, )

    result = subprocess.run ( [ sys.executable, '-c', probe ], capture_output = True, text = True )

    assert result.returncode == 0, (
        "importing style.py must not import a render backend (pyvista / vtk); "
        "subprocess said: %s%s" % ( result.stdout, result.stderr )
    )

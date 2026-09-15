#-----------------------------------------------------------------------------------------------------------------------
# Module:  test_scene_base.py
# Project: gaussian-isosurfaces
# Version: 0.0.0
# Author:  Rohin Gosling
#
# Description:
#
#   Independent acceptance suite for gaussian_isosurfaces.scenes.base.BaseScene.
#
#   This module is written by an INDEPENDENT VERIFIER. It exercises the PUBLIC behaviour of the scene framework - the
#   shared per-frame animation loop in BaseScene.run - but DERIVES every expected value from the observable pipeline
#   and ordering rules, NOT from the internals of base.py. If a check below disagrees with the implementation, the TEST
#   is the oracle: the load-bearing ordering and grid-identity invariants are reported faithfully and never weakened to
#   make a buggy implementation pass (adversarial integrity).
#
#   Where the expectations come from:
#
#   - The per-frame pipeline ORDER (field -> sum -> contour -> set_mesh / camera / axes / render -> record -> advance)
#     is the common data-flow both MATLAB scripts share: each runs a single while loop body, and BaseScene is that body
#     lifted into Python.
#   - The ADVANCE-AFTER-BUILD rule is load-bearing: the time / angle accumulator is advanced ONLY AFTER the per-frame
#     field is built, so frame N's surface uses the pre-increment parameter and the increment shows up only on frame
#     N+1. A buggy "advance first" loop is detectable from the recorded accumulator sequence alone.
#   - The GRID REUSE / REBUILD rule: the SampleGrid + GaussianField are rebuilt ONLY when the resolution step changes
#     and otherwise the SAME objects are reused, so field.grid identity is preserved across constant-step frames.
#   - The STOP conditions: ESC / window-close sets requested_stop and ends the run; in offscreen mode there are no key
#     events, so the frame budget config.frames is the authoritative stop (and is 1-based: frames 1 .. config.frames
#     inclusive, so frames=N runs N times).
#   - RECORDING integration: when a movie path is set, the writer is opened ONCE before the first frame and a frame is
#     written ONCE per rendered frame.
#
#   Testing strategy:
#
#   - The frame-loop LOGIC is GL-free except for the actual renderer calls, so a recording STUB renderer
#     (StubRenderer, no OpenGL) drives every framework-logic test. The loop still runs the REAL field.sum_field +
#     extract_isosurface (both pure-data, no GL), so the meshes are real.
#   - A tiny concrete FakeScene supplies the five abstract hooks deterministically and records what it saw (the
#     accumulator value used by centers, and the grid object behind the current field).
#   - ONE end-to-end test uses the REAL IsosurfaceRenderer offscreen + an MP4 in tmp_path; it is the only GL-dependent
#     test and is gated on a session-scoped gl_available probe. Every STUB-based test runs UNCONDITIONALLY (no GL). All
#     image / movie outputs go to pytest's tmp_path.
#-----------------------------------------------------------------------------------------------------------------------

import os

import pytest

import pyvista as pv

from gaussian_isosurfaces.config      import AppConfig
from gaussian_isosurfaces.style       import swarm_style
from gaussian_isosurfaces.renderer    import IsosurfaceRenderer
from gaussian_isosurfaces.scenes      import SCENES, BaseScene, CinematicScene, SwarmScene
from gaussian_isosurfaces.scenes.base import BaseScene as BaseSceneDirect


#-----------------------------------------------------------------------------------------------------------------------
# Class: StubRenderer
#
# Description:
#
#   A GL-free recording double of the renderer interface the loop drives. It implements exactly the renderer methods
#   BaseScene.run () calls and records what it saw, so the loop's order and stop behaviour can be asserted
#   deterministically with no OpenGL:
#
#   - Methods implemented:
#       - Per-frame: set_mesh, set_camera, set_axes, render, write_frame.
#       - Lifecycle: start, open_movie, show_interactive, close.
#       - Stop: requested_stop property, on_key.
#   - What it records:
#       - Call counts (set_mesh / set_camera / set_axes / render / write_frame / close / start).
#       - The per-frame styles and views seen, in order.
#       - The ordered list of method names, to assert the per-frame pipeline order.
#       - Whether (and with what path) open_movie was called.
#   - Stop control: a test may set stop_after = K to make the stub raise its stop flag once K frames have been
#     rendered (the ESC / window-close stop); when stop_after is None the flag never rises (offscreen).
#
# Attributes:
#
#   stop_after                      : Flip requested_stop to True after this many rendered frames, or None for never.
#   start_count / close_count /     : Call tallies.
#     render_count / set_mesh_count
#     / write_frame_count
#   open_movie_count                : Times open_movie was called (must be <= 1 and BEFORE any write_frame).
#   open_movie_path                 : The path passed to open_movie (None if never called).
#   opened_movie_before_first_write : True iff open_movie happened before the first write_frame.
#   styles_seen / views_seen        : The per-frame style objects and camera views, in order.
#   call_log                        : Ordered method-name log used to assert the per-frame pipeline order.
#   show_interactive_count          : Times the live window was opened (0 offscreen, 1 interactive).
#-----------------------------------------------------------------------------------------------------------------------

class StubRenderer:

    #-------------------------------------------------------------------------------------------------------------------
    # Function: __init__
    #
    # Description:
    #
    #   Create the stub with all tallies zeroed and no stop scheduled (unless stop_after is given).
    #
    # Arguments:
    #
    #   stop_after : Render this many frames, then raise requested_stop (ESC / window-close analogue). None (the
    #                default) means the flag never rises - the frame budget stops the run (offscreen).
    #
    # Returns:
    #
    #   None.
    #-------------------------------------------------------------------------------------------------------------------

    def __init__ ( self, stop_after = None ):

        # Create the stub with all tallies zeroed and no stop scheduled (unless stop_after is given).

        self.stop_after = stop_after

        # Lifecycle + per-frame call tallies.

        self.start_count            = 0
        self.close_count            = 0
        self.render_count           = 0
        self.set_mesh_count         = 0
        self.set_camera_count       = 0
        self.set_axes_count         = 0
        self.write_frame_count      = 0
        self.open_movie_count       = 0
        self.show_interactive_count = 0

        # Recorded arguments / ordering.

        self.open_movie_path                 = None
        self.opened_movie_before_first_write = None
        self.styles_seen                     = []
        self.views_seen                      = []
        self.call_log                        = []

        # Internal stop flag (polled by the loop via the requested_stop property).

        self._requested_stop = False

    #------------------------------------------------------------------------------------------------
    # Lifecycle.
    #------------------------------------------------------------------------------------------------

    def start ( self ):
        """Record the start call and return self (matching the real renderer's ``start`` contract)."""

        self.start_count += 1
        self.call_log.append ( "start" )

        # Return to caller (the real renderer returns self).

        return self

    def open_movie ( self, path ):
        """Record the movie path and that it preceded the first write_frame."""

        self.open_movie_count += 1
        self.open_movie_path = path
        self.call_log.append ( "open_movie" )

        # Capture whether this open happened before any frame was streamed (must be True).

        if self.opened_movie_before_first_write is None:

            self.opened_movie_before_first_write = ( self.write_frame_count == 0 )

    def show_interactive ( self ):
        """Record that the live (non-blocking) window was opened (interactive runs only)."""

        self.show_interactive_count += 1
        self.call_log.append ( "show_interactive" )

    def close ( self ):
        """Record the close call (the loop must always reach this via try / finally)."""

        self.close_count += 1
        self.call_log.append ( "close" )

    #------------------------------------------------------------------------------------------------
    # Per-frame pipeline.
    #------------------------------------------------------------------------------------------------

    def set_mesh ( self, mesh, style ):
        """Record one mesh placement (mesh + style); the style drives the per-frame style assertions."""

        self.set_mesh_count += 1
        self.styles_seen.append ( style )
        self.call_log.append ( "set_mesh" )

    def set_camera ( self, view ):
        """Record one camera update; the view is the style's ``view`` tuple."""

        self.set_camera_count += 1
        self.views_seen.append ( view )
        self.call_log.append ( "set_camera" )

    def set_axes ( self, style ):
        """Record one axes update for the frame's style."""

        self.set_axes_count += 1
        self.call_log.append ( "set_axes" )

    def render ( self ):
        """
        Record one render; if a stop was scheduled, raise the stop flag once that many frames rendered.

        render () is the natural per-frame ``one frame produced`` marker, so the ESC / window-close
        analogue is triggered here: after ``stop_after`` renders the flag rises and the loop's
        end-of-iteration poll ends the run early.
        """

        self.render_count += 1
        self.call_log.append ( "render" )

        # Schedule the ESC / window-close stop once the requested number of frames have rendered.

        if self.stop_after is not None and self.render_count >= self.stop_after:

            self._requested_stop = True

    def write_frame ( self ):
        """Record one streamed frame (only called when ``config.movie_path`` is set)."""

        self.write_frame_count += 1
        self.call_log.append ( "write_frame" )

    #------------------------------------------------------------------------------------------------
    # Stop flag (ESC / window-close).
    #------------------------------------------------------------------------------------------------

    @property
    def requested_stop ( self ):
        """The ESC / window-close stop flag the loop polls each iteration."""

        # Return to caller.

        return self._requested_stop

    def on_key ( self ):
        """Set the stop flag, mirroring the real renderer's ESC callback."""

        self._requested_stop = True


#----------------------------------------------------------------------------------------------------
# FakeScene - a tiny concrete BaseScene supplying the five abstract hooks deterministically.
#
# Description:
#
#   centers (frame)         : records the current accumulator value it used, then returns one centre
#                             derived from it (proves the advance-after-build ordering AND lets a test
#                             read the grid object behind the live field at each frame).
#   style (frame)           : returns a real swarm_style () StyleState (has a .view the loop reads).
#   variance (frame)        : constant 1.0.
#   resolution_step (frame) : a value the test controls - constant by default, or changing at a chosen
#                             frame (drives the grid reuse / rebuild assertions).
#   advance_time ()         : increments the accumulator by 1 (so the recorded sequence reveals order).
#----------------------------------------------------------------------------------------------------

class FakeScene ( BaseScene ):
    """
    A deterministic concrete :class:`BaseScene` for the framework-logic tests.

    Records, per frame, the accumulator value :meth:`centers` used and the grid object behind the
    live field at that moment, so the advance-after-build ordering and the grid reuse / rebuild
    identity are both observable purely from the test side.

    Attributes:
        accumulator: The scene's own time / angle counter (starts at 0; +1 per ``advance_time``).
        recorded_accumulators: The accumulator value seen by ``centers`` on each frame, in order.
        recorded_grids: the live field's grid OBJECT seen by ``centers`` each frame, in order. Stored
            as objects (not ``id`` integers) and thus kept alive, so identity comparison is reliable -
            a raw ``id`` is reused by CPython once a rebuilt grid is garbage-collected.
        recorded_frames: The frame numbers passed to ``centers``, in order (to confirm 1-based 1..N).
        step_schedule: Maps frame -> resolution step; frames not present use ``default_step``.
        default_step: The resolution step for frames not named in ``step_schedule``.
    """

    def __init__ ( self, renderer, config, default_step = 0.5, step_schedule = None ):
        """
        Build a FakeScene over an injected renderer + config with a controllable step schedule.

        Args:
            renderer: The (stub or real) renderer to drive.
            config: The :class:`config.AppConfig`.
            default_step: Resolution step returned by :meth:`resolution_step` for unscheduled frames.
            step_schedule: Optional ``{ frame: step }`` overrides so a test can change the step at a
                chosen frame (driving a grid rebuild). None means a constant ``default_step``.
        """

        super ().__init__ ( renderer, config )

        self.accumulator           = 0
        self.recorded_accumulators = []
        self.recorded_grids        = []
        self.recorded_frames       = []
        self.default_step          = default_step
        self.step_schedule         = dict ( step_schedule or {} )

    def centers ( self, frame ):
        """
        Record the pre-build accumulator + live grid object for this frame, then return one centre.

        Reading ``self._current_field`` here is deliberate: by the time ``run`` calls ``centers`` the
        field for the frame has already been resolved (the field/grid step precedes the volume-sum
        step), so the grid object captured here is exactly the one the frame's volume is summed on. The
        single centre is placed at the origin (always inside the cube) so a real isosurface is produced.

        Args:
            frame: 1-based frame counter.

        Returns:
            A one-element list with a single ``(0.0, 0.0, 0.0)`` centre.
        """

        # Snapshot what this frame saw: the (pre-increment) accumulator, the live grid object (kept
        # alive so identity is reliable - a raw id() would be reused after a rebuilt grid is freed),
        # and the frame number.

        self.recorded_frames.append ( frame )
        self.recorded_accumulators.append ( self.accumulator )
        self.recorded_grids.append ( self._current_field.grid )

        # A single origin-centred bump -> a non-empty metaball at isovalue 0.5.

        return [ ( 0.0, 0.0, 0.0 ) ]

    def style ( self, frame ):
        """Return a real swarm StyleState (its ``.view`` is what the loop feeds ``set_camera``)."""

        # Return to caller.

        return swarm_style ()

    def variance ( self, frame ):
        """Return a constant variance of 1.0 for every frame."""

        # Return to caller.

        return 1.0

    def resolution_step ( self, frame ):
        """
        Return this frame's resolution step from the schedule, else the default.

        Args:
            frame: 1-based frame counter.

        Returns:
            The scheduled step for ``frame`` if present, otherwise ``default_step``.
        """

        # Return to caller.

        return self.step_schedule.get ( frame, self.default_step )

    def advance_time ( self ):
        """Advance the accumulator by one (the loop must call this AFTER the field is built)."""

        self.accumulator += 1


#----------------------------------------------------------------------------------------------------
# Shared config / scene helpers.
#----------------------------------------------------------------------------------------------------

def _offscreen_config ( frames, movie_path = None, half_extent = 4.0 ):
    """
    Build a small offscreen swarm config with a chosen frame budget (and optional movie path).

    A small ``half_extent`` keeps the real ``sum_field`` + contour cheap; offscreen means the only
    stop is the frame budget unless a stub raises ``requested_stop``.

    Args:
        frames: The frame budget (``config.frames``).
        movie_path: Optional MP4 path; None means no recording.
        half_extent: Cube half-extent; small to keep the per-frame data work tiny.

    Returns:
        A frozen :class:`config.AppConfig` for the swarm scene with the given overrides.
    """

    return AppConfig.for_scene ( "swarm" ).with_overrides (
        frames      = frames,
        offscreen   = True,
        half_extent = half_extent,
        movie_path  = movie_path,
    )


#----------------------------------------------------------------------------------------------------
# GL probe (only the single end-to-end MP4 test depends on this; every other test is GL-free).
#----------------------------------------------------------------------------------------------------

def _probe_offscreen_rendering ():
    """
    Try to create a tiny offscreen Plotter and screenshot a sphere.

    Returns:
        ( ok, reason ): ok is True when offscreen rendering produced a non-None image; otherwise ok
        is False and reason explains why (used as the skip message).
    """

    plotter = None

    try:

        plotter = pv.Plotter ( off_screen = True, window_size = ( 64, 64 ) )
        plotter.add_mesh ( pv.Sphere () )
        plotter.show ( auto_close = False )

        image = plotter.screenshot ( return_img = True )

        if image is None:

            return False, "offscreen screenshot returned None (no usable GL context)."

        return True, ""

    except Exception as error:                                          # noqa: BLE001 - any GL failure -> skip.

        return False, f"offscreen rendering unavailable: {error!r}"

    finally:

        if plotter is not None:

            try:

                plotter.close ()

            except Exception:                                           # noqa: BLE001 - best-effort cleanup.

                pass


@pytest.fixture ( scope = "session" )
def gl_available ():
    """
    Session-scoped GL probe; skips the (single) render-dependent test when offscreen GL is unavailable.

    Returns:
        True when offscreen rendering works. When it does not, the test is skipped with the probe's
        reason, so every GL-free stub-based test still runs on a headless box.
    """

    ok, reason = _probe_offscreen_rendering ()

    if not ok:

        pytest.skip ( reason )

    return True

#====================================================================================================
# Registry mechanism - SCENES exists and BaseScene is re-exported (cinematic + swarm)
#====================================================================================================

def test_scenes_registry_has_cinematic_entry ():
    """
    The ``SCENES`` registry carries the ``'cinematic'`` and ``'swarm'`` entries.

    ``CinematicScene`` is registered under ``'cinematic'`` and ``SwarmScene`` under ``'swarm'``, so the
    dict holds exactly those two entries, each mapping to the corresponding :class:`BaseScene` subclass.
    """

    assert isinstance ( SCENES, dict )
    assert SCENES == { "cinematic": CinematicScene, "swarm": SwarmScene }
    assert SCENES [ "cinematic" ] is CinematicScene
    assert SCENES [ "swarm" ] is SwarmScene
    assert issubclass ( SCENES [ "cinematic" ], BaseScene )
    assert issubclass ( SCENES [ "swarm" ], BaseScene )


def test_base_scene_reexport_is_the_same_class ():
    """``scenes.BaseScene`` re-exports the very class defined in ``scenes.base`` (no shadowing copy)."""

    assert BaseScene is BaseSceneDirect
    assert issubclass ( FakeScene, BaseScene )

#====================================================================================================
# Test 1 - FRAME-COUNT STOP: run () renders EXACTLY config.frames frames
#====================================================================================================

@pytest.mark.parametrize ( "frames", [ 1, 3, 5, 8 ] )
def test_run_renders_exactly_frame_budget ( frames ):
    """
    With nothing stopping early, ``run`` renders EXACTLY ``config.frames`` frames.

    Offscreen mode fires no key events, so the frame budget is the authoritative stop. The loop is
    1-based (frames 1 .. config.frames inclusive), so frames=N must render N frames - not N-1 and not
    N+1 (the load-bearing off-by-one). ``set_mesh`` and ``render`` happen once per frame, so both
    tallies must equal the budget, as must ``run``'s returned frame count.
    """

    stub  = StubRenderer ()
    scene = FakeScene ( stub, _offscreen_config ( frames = frames ) )

    rendered = scene.run ()

    assert rendered == frames
    assert stub.set_mesh_count == frames
    assert stub.render_count == frames
    assert stub.set_camera_count == frames
    assert stub.set_axes_count == frames


def test_run_lifecycle_start_then_loop_then_close ():
    """
    ``run`` starts the renderer ONCE before the loop and closes it ONCE after (start ... close).

    Offscreen + no recording: open_movie / show_interactive are never called, so the lifecycle is a
    single ``start`` then the per-frame body then a single ``close`` (the loop's try / finally).
    """

    stub  = StubRenderer ()
    scene = FakeScene ( stub, _offscreen_config ( frames = 3 ) )

    scene.run ()

    assert stub.start_count == 1
    assert stub.close_count == 1
    assert stub.open_movie_count == 0
    assert stub.show_interactive_count == 0

    # start is the first call and close is the last (the loop body sits strictly between them).

    assert stub.call_log [ 0 ] == "start"
    assert stub.call_log [ -1 ] == "close"


def test_run_per_frame_pipeline_order ():
    """
    Each frame drives the renderer in the shared data-flow order: set_mesh, set_camera,
    set_axes, render (and write_frame only when recording, covered separately).

    The relative order of these four renderer calls within a frame is the shared pipeline contract; a
    re-ordering (e.g. rendering before placing the mesh) would corrupt the frame. Here, with no movie,
    the body of every frame must be exactly that quad in that order.
    """

    stub  = StubRenderer ()
    scene = FakeScene ( stub, _offscreen_config ( frames = 2 ) )

    scene.run ()

    # Strip lifecycle calls; what remains is the concatenation of per-frame bodies.

    body = [ name for name in stub.call_log if name in ( "set_mesh", "set_camera", "set_axes", "render" ) ]

    expected_one_frame = [ "set_mesh", "set_camera", "set_axes", "render" ]

    assert body == expected_one_frame * 2

#====================================================================================================
# Test 2 - ADVANCE-AFTER-BUILD ORDERING (the load-bearing rule)
#====================================================================================================

@pytest.mark.parametrize ( "frames", [ 1, 4, 7 ] )
def test_advance_time_runs_after_field_is_built ( frames ):
    """
    The accumulator value RECORDED by ``centers`` each frame is the PRE-increment value.

    ``advance_time`` does +1 from 0, so a correct loop (advance AFTER building the field) records
    [0, 1, 2, ..., N-1] and leaves the accumulator at N after the run. A buggy loop that advanced
    FIRST would record [1, 2, ..., N] - so this sequence is a faithful discriminator of the ordering.
    This advance-after-build rule is load-bearing; it MUST NOT be weakened.
    """

    stub  = StubRenderer ()
    scene = FakeScene ( stub, _offscreen_config ( frames = frames ) )

    scene.run ()

    assert scene.recorded_accumulators == list ( range ( frames ) )      # [0, 1, ..., frames-1]
    assert scene.accumulator == frames                         # advanced once per frame
    assert scene.recorded_frames == list ( range ( 1, frames + 1 ) )  # 1-based 1..frames

#====================================================================================================
# Test 3 - GRID REUSE ON CONSTANT STEP: one grid object across all frames
#====================================================================================================

def test_constant_step_reuses_the_same_grid_object ():
    """
    With a constant resolution step, the SampleGrid / GaussianField is built ONCE and reused for every
    frame, so ``field.grid`` identity is preserved across all frames.

    The FakeScene records ``id(self._current_field.grid)`` on each frame; a correct (caching) loop
    yields exactly ONE distinct id. A loop that rebuilt the grid every frame would yield ``frames``
    distinct ids - so the distinct-id count is a faithful identity check.
    """

    frames = 6
    stub   = StubRenderer ()
    scene  = FakeScene ( stub, _offscreen_config ( frames = frames ), default_step = 0.5 )

    scene.run ()

    assert len ( scene.recorded_grids ) == frames
    assert len ( set ( scene.recorded_grids ) ) == 1                  # exactly one grid object, reused

#====================================================================================================
# Test 4 - GRID REBUILD ON STEP CHANGE: a new grid appears at/after the step change
#====================================================================================================

def test_step_change_rebuilds_grid_and_is_stable_within_each_run ():
    """
    Changing the resolution step at frame K rebuilds the grid (a new object), and within each
    constant-step stretch the grid is stable.

    Schedule: step 0.5 for frames 1-3, then step 0.25 from frame 4 onward (a permanent change at K=4).
    Expectations derived purely from the rule "rebuild iff the step changed":
    - Exactly TWO distinct grid ids overall (one per step value).
    - Frames 1-3 share one id; frames 4-6 share a second, different id.
    - The id changes exactly at the step boundary (frame 4), nowhere else.
    """

    frames        = 6
    change_frame  = 4
    step_schedule = { frame: 0.25 for frame in range ( change_frame, frames + 1 ) }

    stub = StubRenderer ()
    scene = FakeScene (
        stub,
        _offscreen_config ( frames = frames ),
        default_step  = 0.5,
        step_schedule = step_schedule,
    )

    scene.run ()

    grid_ids = scene.recorded_grids

    assert len ( grid_ids ) == frames

    # Two distinct grids total (one per distinct step value).

    assert len ( set ( grid_ids ) ) == 2

    # The first stretch (frames 1-3, step 0.5) is one stable grid.

    first_stretch = grid_ids [ : change_frame - 1 ]
    assert len ( set ( first_stretch ) ) == 1

    # The second stretch (frames 4-6, step 0.25) is one stable grid, different from the first.

    second_stretch = grid_ids [ change_frame - 1 : ]
    assert len ( set ( second_stretch ) ) == 1
    assert second_stretch [ 0 ] != first_stretch [ 0 ]

    # The id changes EXACTLY at the boundary: identical at frame 3 vs the run start, new at frame 4.

    assert grid_ids [ change_frame - 2 ] == first_stretch [ 0 ]            # frame 3 still the old grid
    assert grid_ids [ change_frame - 1 ] != grid_ids [ change_frame - 2 ]  # frame 4 is the new grid


def test_step_revert_rebuilds_again_even_to_a_seen_value ():
    """
    The cache keys ONLY on the immediately-previous step: a step that changes away and
    then BACK still triggers a rebuild on the way back (no memo of older grids).

    Schedule of steps by frame: [0.5, 0.5, 0.25, 0.25, 0.5] -> the value reverts to 0.5 at frame 5.
    A previous-step-only cache must rebuild at frame 3 (0.5->0.25) and again at frame 5 (0.25->0.5),
    so frame 5's grid is a NEW object distinct from frame 1-2's grid even though the step value matches.
    """

    steps_by_frame = { 1: 0.5, 2: 0.5, 3: 0.25, 4: 0.25, 5: 0.5 }

    stub = StubRenderer ()
    scene = FakeScene (
        stub,
        _offscreen_config ( frames = 5 ),
        default_step  = 0.5,
        step_schedule = steps_by_frame,
    )

    scene.run ()

    grid_ids = scene.recorded_grids

    # Frames 1-2 share grid A; frames 3-4 share grid B (!= A); frame 5 is grid C, distinct from both.

    assert grid_ids [ 0 ] == grid_ids [ 1 ]                               # frames 1, 2: same (step 0.5)
    assert grid_ids [ 2 ] == grid_ids [ 3 ]                               # frames 3, 4: same (step 0.25)
    assert grid_ids [ 2 ] != grid_ids [ 0 ]                               # rebuilt at the 0.5 -> 0.25 change
    assert grid_ids [ 4 ] != grid_ids [ 0 ]                               # reverting to 0.5 still rebuilds
    assert grid_ids [ 4 ] != grid_ids [ 2 ]                               # ... a fresh object, not the old one
    assert len ( set ( grid_ids ) ) == 3                               # three distinct grids total

#====================================================================================================
# Test 5 - ESC / requested_stop EARLY STOP
#====================================================================================================

@pytest.mark.parametrize ( "stop_after,frames", [ ( 2, 10 ), ( 1, 5 ), ( 4, 9 ) ] )
def test_requested_stop_ends_run_early ( stop_after, frames ):
    """
    When the renderer raises ``requested_stop`` after K frames (K < budget), ``run`` stops early:
    it renders K frames, not the full budget.

    The stub flips the flag inside ``render`` once K frames have rendered; the loop polls the flag at
    the END of each iteration, so the frame that triggered the stop still completes and the run ends
    at exactly K rendered frames. The accumulator was advanced once per rendered frame, so it is K.
    ``close`` still runs (try / finally).
    """

    stub  = StubRenderer ( stop_after = stop_after )
    scene = FakeScene ( stub, _offscreen_config ( frames = frames ) )

    rendered = scene.run ()

    assert rendered == stop_after
    assert stub.set_mesh_count == stop_after
    assert stub.render_count == stop_after
    assert scene.accumulator == stop_after
    assert stub.close_count == 1                                     # closed despite the early stop


def test_requested_stop_after_budget_does_not_extend_run ():
    """
    The frame budget is authoritative when it is the earlier stop: a stop scheduled for AFTER the
    budget never fires, so the run is exactly ``config.frames`` frames.

    Here stop_after == frames, so the flag rises on the final frame's render - but the loop would end
    anyway. The result must be the budget, never more.
    """

    frames = 4
    stub   = StubRenderer ( stop_after = frames )                       # stop coincides with the last frame
    scene  = FakeScene ( stub, _offscreen_config ( frames = frames ) )

    rendered = scene.run ()

    assert rendered == frames
    assert stub.render_count == frames

#====================================================================================================
# Test 6 - RECORDING INTEGRATION
#====================================================================================================

def test_recording_opens_movie_once_before_first_write ( tmp_path ):
    """
    With ``config.movie_path`` set, ``open_movie`` is called ONCE, BEFORE any ``write_frame``, and one
    frame is written per rendered frame.

    The writer must be opened before the first streamed frame (a frame cannot be written to an unopened
    movie), and there is exactly one streamed frame per rendered frame, so write_frame_count == frames.
    The path handed to ``open_movie`` is exactly the configured movie path.
    """

    frames     = 4
    movie_path = str ( tmp_path / "loop_stub.mp4" )

    stub  = StubRenderer ()
    scene = FakeScene ( stub, _offscreen_config ( frames = frames, movie_path = movie_path ) )

    scene.run ()

    assert stub.open_movie_count == 1
    assert stub.open_movie_path == movie_path
    assert stub.opened_movie_before_first_write is True
    assert stub.write_frame_count == frames

    # open_movie precedes every write_frame in the ordered call log (no frame streamed before the open).

    open_index        = stub.call_log.index ( "open_movie" )
    first_write_index = stub.call_log.index ( "write_frame" )

    assert open_index < first_write_index


def test_no_recording_never_opens_movie_or_writes_frames ():
    """
    With ``movie_path`` None, ``open_movie`` and ``write_frame`` are NEVER called and ``run`` still
    completes the full budget (no recording is a valid, complete run).
    """

    frames = 5
    stub   = StubRenderer ()
    scene  = FakeScene ( stub, _offscreen_config ( frames = frames, movie_path = None ) )

    rendered = scene.run ()

    assert rendered == frames
    assert stub.open_movie_count == 0
    assert stub.write_frame_count == 0
    assert "open_movie" not in stub.call_log
    assert "write_frame" not in stub.call_log


def test_recording_stops_early_writes_only_rendered_frames ( tmp_path ):
    """
    A recorded run that stops early (ESC) writes exactly the rendered frames - never the full budget -
    and still closes. open_movie still happens once before the first write.
    """

    frames     = 8
    stop_after = 3
    movie_path = str ( tmp_path / "loop_stub_early.mp4" )

    stub  = StubRenderer ( stop_after = stop_after )
    scene = FakeScene ( stub, _offscreen_config ( frames = frames, movie_path = movie_path ) )

    rendered = scene.run ()

    assert rendered == stop_after
    assert stub.write_frame_count == stop_after
    assert stub.open_movie_count == 1
    assert stub.opened_movie_before_first_write is True
    assert stub.close_count == 1


def test_close_runs_even_when_a_frame_raises ():
    """
    ``run`` closes the renderer via try / finally even when a frame body raises (the renderer's VTK
    state must always be released).

    A renderer whose ``render`` raises on a chosen frame must still see ``close`` called exactly once,
    and the exception must propagate out of ``run`` (the loop does not swallow it).
    """

    class ExplodingRenderer ( StubRenderer ):
        """A stub whose ``render`` raises on the second frame, to exercise the finally-close path."""

        def render ( self ):
            """Raise on the second render; otherwise behave like the base stub."""

            super ().render ()

            if self.render_count == 2:

                raise RuntimeError ( "boom in frame 2" )

    stub  = ExplodingRenderer ()
    scene = FakeScene ( stub, _offscreen_config ( frames = 5 ) )

    with pytest.raises ( RuntimeError, match = "boom in frame 2" ):

        scene.run ()

    assert stub.close_count == 1                                        # finally always closes

#====================================================================================================
# Interactive (non-offscreen) lifecycle - show_interactive opens the live window before the loop
#====================================================================================================

def test_interactive_run_opens_live_window_before_loop ():
    """
    A non-offscreen run opens the live (non-blocking) window via ``show_interactive`` once, before the
    per-frame loop (the loop owns cadence after the window opens).

    Using the stub keeps this GL-free: offscreen is False, so ``show_interactive`` must be called
    exactly once, and it must precede the first ``set_mesh``.
    """

    config = AppConfig.for_scene ( "swarm" ).with_overrides (
        frames      = 3,
        offscreen   = False,
        half_extent = 4.0,
    )

    stub  = StubRenderer ()
    scene = FakeScene ( stub, config )

    scene.run ()

    assert stub.show_interactive_count == 1

    show_index      = stub.call_log.index ( "show_interactive" )
    first_set_index = stub.call_log.index ( "set_mesh" )

    assert show_index < first_set_index

#====================================================================================================
# Test 7 - END-TO-END REAL RENDERER (GL, SKIPPABLE): a real offscreen MP4 is produced
#====================================================================================================

def test_end_to_end_real_renderer_writes_mp4 ( gl_available, tmp_path ):
    """
    With the REAL :class:`IsosurfaceRenderer` offscreen and a movie path, ``run`` produces a
    non-trivial MP4 (streamed recording).

    This is the ONLY GL-dependent test (gated on ``gl_available``); it exercises the full scene wiring
    end to end - real field -> real contour -> real renderer -> real MP4 - and asserts the file exists
    and is > ~1 KB (a real H.264 stream, not an empty container). Output goes to tmp_path. Structure,
    not pixels, is the contract.
    """

    frames     = 4
    movie_path = tmp_path / "scene_loop.mp4"

    config = AppConfig.for_scene ( "swarm" ).with_overrides (
        frames      = frames,
        offscreen   = True,
        half_extent = 4.0,
        movie_path  = str ( movie_path ),
        window_size = ( 200, 200 ),
        fps         = 12,
    )

    renderer = IsosurfaceRenderer ( config )
    scene    = FakeScene ( renderer, config )

    rendered = scene.run ()

    assert rendered == frames
    assert movie_path.exists ()
    assert os.path.getsize ( movie_path ) > 1024

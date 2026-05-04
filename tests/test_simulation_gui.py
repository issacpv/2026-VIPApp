"""Stage 6c tests: SimulationPanel + View3D.show_pose wiring.

Nine tests, mapped to the prompt:

1. test_simulation_panel_run_button_populates_results
2. test_joint_slider_drives_pose_when_result_present
3. test_slider_at_zero_degrees_corresponds_to_minus_pi_over_2_radians
4. test_simulation_invalidated_on_lattice_change
5. test_play_button_disabled_without_result
6. test_load_axis_uses_world_frame_y
7. test_run_simulation_does_not_crash_on_degenerate_lattice
8. test_outdated_state_clears_pose_in_view_3d
9. test_play_button_animates_via_qtimer
"""

import math
import os
import sys

import numpy as np
import pytest

# Force headless Qt before importing anything that touches QtGui/QtWidgets.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from PyQt6.QtWidgets import QApplication
from PyQt6.QtTest import QTest
from scipy.spatial.transform import Rotation

from auxetic import Lattice
from auxetic_studio.simulation_panel import (
    slider_to_simulator_theta,
    simulator_theta_to_slider,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication(sys.argv)
    yield app


@pytest.fixture
def main_window(qapp):
    from auxetic_studio import MainWindow
    win = MainWindow(headless_3d=True)
    yield win
    win.close()


# ---------------------------------------------------------------------------
# 1. Run Simulation populates the panel state and readout
# ---------------------------------------------------------------------------

def test_simulation_panel_run_button_populates_results(main_window):
    win = main_window
    panel = win.simulation_panel

    assert panel._sim_result is None  # nothing yet
    panel.run_simulation()

    assert panel._sim_result is not None
    assert panel._tile_system is not None
    assert panel._poissons_ratio is not None
    assert panel._locking_info is not None
    text = panel.readout.text()
    assert "Poisson's ratio" in text


# ---------------------------------------------------------------------------
# 2. Slider drives View3D.show_pose when a fresh result is present
# ---------------------------------------------------------------------------

def test_joint_slider_drives_pose_when_result_present(main_window):
    """Slider at 90° corresponds to simulator θ = 0 (rest pose). The
    nearest sample in the trajectory is the centre of the array. We
    verify ``view_3d.show_pose`` was called with a tile_system + a
    pose vector matching that sample.

    Note: the slider already sits at 90° at construction (initial
    ``joint_angle = 0`` rad → slider 90°), so we have to nudge it
    away first to force a ``valueChanged`` signal when we land at 90."""
    win = main_window
    panel = win.simulation_panel
    panel.run_simulation()

    # Nudge slider away from the rest position, then reset the spy.
    panel.slider.setValue(int(round(45.0 * panel.SLIDER_SCALE)))
    win.view_3d.last_show_pose_args = None

    # Slider at 90° → simulator θ ≈ 0 (rest, middle of the trajectory).
    panel.slider.setValue(int(round(90.0 * panel.SLIDER_SCALE)))

    args = win.view_3d.last_show_pose_args
    assert args is not None, "show_pose was not called"
    tile_system, pose = args
    assert tile_system is panel._tile_system

    # The trajectory has 181 samples on [-π/2, +π/2]; θ=0 is at index 90.
    expected_pose = panel._sim_result.poses[90]
    np.testing.assert_allclose(pose, expected_pose, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Convention helpers (the boundary)
# ---------------------------------------------------------------------------

def test_slider_at_zero_degrees_corresponds_to_minus_pi_over_2_radians():
    """The two convention helpers — the only place slider↔simulator
    mapping is allowed to live — must implement the SPEC §6.2
    mapping: slider 0° ↔ simulator -π/2; 90° ↔ 0; 180° ↔ +π/2."""
    assert slider_to_simulator_theta(0.0)   == pytest.approx(-math.pi / 2.0)
    assert slider_to_simulator_theta(90.0)  == pytest.approx(0.0,        abs=1e-12)
    assert slider_to_simulator_theta(180.0) == pytest.approx(+math.pi / 2.0)

    # Inverse round-trip
    assert simulator_theta_to_slider(-math.pi / 2.0) == pytest.approx(0.0,   abs=1e-9)
    assert simulator_theta_to_slider(0.0)            == pytest.approx(90.0,  abs=1e-9)
    assert simulator_theta_to_slider(+math.pi / 2.0) == pytest.approx(180.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 4. Lattice modification invalidates the simulation
# ---------------------------------------------------------------------------

def test_simulation_invalidated_on_lattice_change(main_window):
    win = main_window
    panel = win.simulation_panel
    panel.run_simulation()
    assert panel._is_outdated is False
    assert panel._sim_result is not None

    # Push a parameter change command (mode 1 → mode 6) — this is a
    # structural change and must invalidate.
    inspector = win.inspector
    idx_mode_6 = inspector.mode_combo.findData(6)
    inspector.mode_combo.setCurrentIndex(idx_mode_6)

    assert panel._is_outdated is True
    assert "outdated" in panel.readout.text().lower()


# ---------------------------------------------------------------------------
# 5. Play button is gated on (fresh result, not outdated)
# ---------------------------------------------------------------------------

def test_play_button_disabled_without_result(main_window):
    win = main_window
    panel = win.simulation_panel

    # Fresh panel — no result yet.
    assert panel.play_button.isEnabled() is False

    # After running — enabled.
    panel.run_simulation()
    assert panel.play_button.isEnabled() is True

    # After invalidation — disabled again.
    panel.mark_outdated()
    assert panel.play_button.isEnabled() is False


# ---------------------------------------------------------------------------
# 6. Load axis fixed in world frame (-Y)
# ---------------------------------------------------------------------------

def test_load_axis_uses_world_frame_y(main_window):
    """SPEC §6.1 / Stage 6c contract: the load axis is fixed at
    world-frame -Y regardless of how the lattice has been rotated.
    The tile vertices already reflect the rotation (Stage 6a's
    from_lattice applies world_transform), so a fixed load axis is
    what makes a rotated lattice line up differently against it."""
    win = main_window

    # 2D mode — load axis should be 2-vector [0, -1].
    win.lattice = Lattice(mode=1, n_points=5, ratio=0.35, seed=42)
    win.lattice.rigid_rotation = Rotation.from_euler("z", 45, degrees=True)
    win.simulation_panel.set_lattice(win.lattice)
    win.simulation_panel.run_simulation()
    sim = win.simulation_panel._simulator
    assert sim.dimension == 2
    np.testing.assert_allclose(sim.load_axis, np.array([0.0, -1.0]))

    # 3D mode — load axis should be 3-vector [0, -1, 0].
    win.lattice = Lattice(mode=6, n_points=8, ratio=0.35, seed=42)
    win.lattice.rigid_rotation = Rotation.from_euler("z", 90, degrees=True)
    win.simulation_panel.set_lattice(win.lattice)
    win.simulation_panel.run_simulation()
    sim = win.simulation_panel._simulator
    assert sim.dimension == 3
    np.testing.assert_allclose(sim.load_axis, np.array([0.0, -1.0, 0.0]))


# ---------------------------------------------------------------------------
# 7. Simulator failures surface in the readout, never crash the GUI
# ---------------------------------------------------------------------------

def test_run_simulation_does_not_crash_on_degenerate_lattice(main_window):
    """Construct a lattice that's likely to raise during simulation
    setup (mode 1 with extremely few points), patch the simulator to
    force a failure, click Run Simulation, verify the readout shows
    the error and the panel/window are still responsive."""
    win = main_window
    panel = win.simulation_panel

    # Force a guaranteed failure — monkey-patch TileSystem.from_lattice
    # to raise. The panel's try/except must catch it.
    import auxetic_studio.simulation_panel as sp_module
    original = sp_module.TileSystem.from_lattice

    class _BoomError(RuntimeError):
        pass

    def _boom(_lattice):
        raise _BoomError("synthetic test failure")

    sp_module.TileSystem.from_lattice = staticmethod(_boom)
    try:
        panel.run_simulation()  # must NOT raise
    finally:
        sp_module.TileSystem.from_lattice = original

    # Result was cleared; error surfaced in readout; window still alive.
    assert panel._sim_result is None
    assert panel._last_error is not None
    assert "synthetic test failure" in panel._last_error
    assert "Simulation failed" in panel.readout.text()
    # Sanity: the panel's slider still responds.
    panel.slider.setValue(int(round(90.0 * panel.SLIDER_SCALE)))


# ---------------------------------------------------------------------------
# 8. Invalidating clears the View3D pose
# ---------------------------------------------------------------------------

def test_outdated_state_clears_pose_in_view_3d(main_window):
    win = main_window
    panel = win.simulation_panel
    panel.run_simulation()

    # Drive the slider to set a pose in View3D. Nudge to 45° (away
    # from the construction-time 90°) to force a valueChanged event.
    panel.slider.setValue(int(round(45.0 * panel.SLIDER_SCALE)))
    assert win.view_3d.last_show_pose_args is not None
    assert win.view_3d._pose_view_active is True

    # Invalidating must call clear_pose() which drops show_pose state.
    panel.mark_outdated()
    assert win.view_3d._pose_view_active is False
    assert win.view_3d.last_show_pose_args is None


# ---------------------------------------------------------------------------
# 9. Play button drives the slider via QTimer
# ---------------------------------------------------------------------------

def test_play_button_animates_via_qtimer(main_window, qapp):
    """The Play toggle starts a QTimer that advances the slider on
    each tick. We don't time-pump via ``QTest.qWait`` because that
    spins Qt's full event loop — which on Windows + Python 3.14 +
    PyQt6 + offscreen Qt + accumulated state from prior tests in
    the same process triggers an access violation in VTK's offscreen
    GL path. Instead, we drive the timer slot directly to verify
    the *structural claim* (timer is active, ticks advance the
    slider, toggling off stops the timer) without needing a real
    event loop run."""
    win = main_window
    panel = win.simulation_panel
    panel.run_simulation()

    start_value = panel.slider.value()
    panel.play_button.setChecked(True)
    assert panel._play_timer.isActive(), "play timer not started by toggle"

    # Drive the timer slot manually, simulating several ticks.
    for _ in range(10):
        panel._on_play_tick()

    advanced_value = panel.slider.value()
    assert advanced_value != start_value, (
        "slider did not advance during play "
        f"(start={start_value}, after={advanced_value})"
    )

    # Toggling off stops the timer.
    panel.play_button.setChecked(False)
    assert not panel._play_timer.isActive(), "play timer not stopped by toggle"

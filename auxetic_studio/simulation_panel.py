"""Simulation panel dock — SPEC §6.2 / §7.

A sibling of the inspector. Currently hosts the joint-angle slider
(0°-180° per §6.2's bistable cycle range) and a Play button stub. The
real animation work lands in Stage 6; this dock exists so Stage 6 has
a home to grow into without ripping the joint slider out of the
inspector.

The slider/spinbox are wired to ``lattice.joint_angle`` (radians).
They emit ``jointAngleChangeRequested(old_rad, new_rad)`` on slider
**release** rather than every tick — debouncing so a slow drag
doesn't spam the undo stack with hundreds of single-step rotations.
"""

from __future__ import annotations

import math

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDockWidget,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QGroupBox,
    QLabel,
    QSlider,
    QDoubleSpinBox,
    QPushButton,
)


# SPEC §6.2: θ ∈ [0°, 180°] — half the bistable cycle, since the other
# half is a mirror.
_MIN_DEG = 0.0
_MAX_DEG = 180.0


class SimulationPanel(QDockWidget):
    # Pushed on slider release (not on every tick — see __init__).
    jointAngleChangeRequested = pyqtSignal(float, float)  # old_rad, new_rad

    # Stage 6 hook — does nothing yet; Play button is disabled.
    playRequested = pyqtSignal()

    def __init__(self, lattice, parent=None):
        super().__init__("Simulation", parent)
        self.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )

        self._lattice = lattice
        self._suspend = False
        # Captured at slider press; the angle to compare against on
        # release so the QUndoStack receives one (old, new) pair per
        # interaction instead of one per pixel.
        self._press_angle_rad: float | None = None

        body = QWidget(self)
        outer = QVBoxLayout(body)
        outer.setContentsMargins(8, 8, 8, 8)

        # ---- Joint angle (SPEC §6.2) -------------------------------------
        joint_box = QGroupBox("Joint angle (kirigami DOF)", body)
        joint_form = QFormLayout(joint_box)

        slider_row = QWidget(joint_box)
        slider_layout = QHBoxLayout(slider_row)
        slider_layout.setContentsMargins(0, 0, 0, 0)

        # The slider works in tenths of a degree to give sub-degree
        # precision without a QDoubleSlider.
        self._SCALE = 10
        self.slider = QSlider(Qt.Orientation.Horizontal, slider_row)
        self.slider.setRange(int(_MIN_DEG * self._SCALE),
                              int(_MAX_DEG * self._SCALE))
        self.slider.setSingleStep(self._SCALE)         # 1°
        self.slider.setPageStep(self._SCALE * 10)      # 10°
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderReleased.connect(self._on_slider_released)

        self.spin = QDoubleSpinBox(slider_row)
        self.spin.setRange(_MIN_DEG, _MAX_DEG)
        self.spin.setDecimals(1)
        self.spin.setSingleStep(1.0)
        self.spin.setSuffix("°")
        self.spin.editingFinished.connect(self._on_spin_committed)
        self.spin.valueChanged.connect(self._on_spin_changed)

        slider_layout.addWidget(self.slider, 1)
        slider_layout.addWidget(self.spin)

        joint_form.addRow(QLabel("θ"), slider_row)
        outer.addWidget(joint_box)

        # ---- Play (Stage 6 stub) -----------------------------------------
        play_row = QWidget(body)
        play_layout = QHBoxLayout(play_row)
        play_layout.setContentsMargins(0, 0, 0, 0)
        self.play_button = QPushButton("▶ Play", play_row)
        self.play_button.setEnabled(False)
        self.play_button.setToolTip("Animation lands in Stage 6")
        self.play_button.clicked.connect(self.playRequested.emit)
        play_layout.addWidget(self.play_button)
        play_layout.addStretch(1)
        outer.addWidget(play_row)

        outer.addStretch(1)
        self.setWidget(body)

        self.refresh_from_lattice()

    # ---- public API -----------------------------------------------------

    def set_lattice(self, lattice) -> None:
        self._lattice = lattice
        self.refresh_from_lattice()

    def refresh_from_lattice(self) -> None:
        """Sync widgets from ``lattice.joint_angle`` without re-emitting
        signals. Used after undo/redo or file-load."""
        self._suspend = True
        try:
            deg = math.degrees(float(self._lattice.joint_angle))
            deg = max(_MIN_DEG, min(_MAX_DEG, deg))
            self.slider.setValue(int(round(deg * self._SCALE)))
            self.spin.setValue(deg)
        finally:
            self._suspend = False

    # ---- handlers -------------------------------------------------------

    def _slider_value_deg(self) -> float:
        return float(self.slider.value()) / self._SCALE

    def _on_slider_pressed(self) -> None:
        # Stash the angle at press so release can emit (old, new).
        self._press_angle_rad = float(self._lattice.joint_angle)

    def _on_slider_released(self) -> None:
        if self._suspend or self._press_angle_rad is None:
            return
        new_rad = math.radians(self._slider_value_deg())
        old_rad = self._press_angle_rad
        self._press_angle_rad = None
        if abs(new_rad - old_rad) < 1e-12:
            return
        self.jointAngleChangeRequested.emit(old_rad, new_rad)

    def _on_slider_changed(self, value: int) -> None:
        # Live feedback only: keep the spinbox in sync, but DO NOT emit
        # the change request — that fires once on release (debounced).
        if self._suspend:
            return
        self._suspend = True
        try:
            self.spin.setValue(self._slider_value_deg())
        finally:
            self._suspend = False

    def _on_spin_changed(self, value: float) -> None:
        # Mirror to slider for visual sync (no command yet).
        if self._suspend:
            return
        self._suspend = True
        try:
            self.slider.setValue(int(round(value * self._SCALE)))
        finally:
            self._suspend = False

    def _on_spin_committed(self) -> None:
        # Spin box edit committed (Enter / focus-out) → push command
        # if the value actually changed.
        if self._suspend:
            return
        new_rad = math.radians(self.spin.value())
        old_rad = float(self._lattice.joint_angle)
        if abs(new_rad - old_rad) < 1e-12:
            return
        self.jointAngleChangeRequested.emit(old_rad, new_rad)

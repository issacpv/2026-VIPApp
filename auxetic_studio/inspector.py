"""Right-hand inspector panel.

Hosts Qt widgets bound to:

- ``lattice.mode`` / ``n_points`` / ``ratio`` / ``nz_layers`` — emitted
  via ``parameterChanged(field, old, new)``
- ``lattice.rigid_rotation`` (SPEC §6.1) — emitted via
  ``rotationChangeRequested(old_rotation, new_rotation)``. The widget
  set is mode-dependent: a single Z-angle spinbox in 2D modes; three
  Euler XYZ spinboxes (extrinsic, applied X→Y→Z) in 3D modes.
- ``lattice.flipped`` (SPEC §6.1 special case) — emitted via
  ``flipChangeRequested(old, new)``.

The MainWindow catches these signals and wraps them in undoable
commands; the inspector itself never mutates the lattice — undo/redo
must always end up at a coherent UI + lattice state.
"""

from __future__ import annotations

import math

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget,
    QFormLayout,
    QSpinBox,
    QDoubleSpinBox,
    QComboBox,
    QLabel,
    QGroupBox,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QGridLayout,
)
from scipy.spatial.transform import Rotation


# Modes from auxetic.geometry.generate_points:
#   0/1 = random 2D Delaunay (flat)
#   2   = random 2D Delaunay (extruded)
#   3   = random 3D Delaunay
#   4   = symmetric 2D grid (flat)
#   5   = symmetric 2D grid (extruded)
#   6   = symmetric 3D grid (tetrahedral)
MODE_LABELS = [
    (1, "1 — random 2D, flat"),
    (2, "2 — random 2D, extruded"),
    (3, "3 — random 3D"),
    (4, "4 — symmetric 2D grid, flat"),
    (5, "5 — symmetric 2D grid, extruded"),
    (6, "6 — symmetric 3D grid"),
]

_2D_MODES = (1, 2, 4, 5)
_3D_MODES = (3, 6)


# SPEC §6 preset orientations (3D mode). One source of truth per the
# prompt. Top / Reset both = identity; the 3D-mode UI exposes both
# anyway because Reset is the explicit "snap back" button.
PRESET_ROTATIONS: dict[str, Rotation] = {
    "Top":   Rotation.identity(),
    "Front": Rotation.from_euler("x", 90, degrees=True),
    "Side":  Rotation.from_euler("y", 90, degrees=True),
    "Reset": Rotation.identity(),
}


class InspectorPanel(QWidget):
    parameterChanged        = pyqtSignal(str, object, object)
    rotationChangeRequested = pyqtSignal(object, object)
    flipChangeRequested     = pyqtSignal(bool, bool)

    def __init__(self, lattice, parent=None):
        super().__init__(parent)
        self._lattice = lattice
        self._suspend = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)

        # =================================================================
        # Lattice section
        # =================================================================
        lat_box = QGroupBox("Lattice", self)
        form = QFormLayout(lat_box)

        self.mode_combo = QComboBox(lat_box)
        for value, label in MODE_LABELS:
            self.mode_combo.addItem(label, value)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        self.n_points_spin = QSpinBox(lat_box)
        self.n_points_spin.setRange(2, 4096)
        self.n_points_spin.valueChanged.connect(self._on_n_points_changed)

        self.ratio_spin = QDoubleSpinBox(lat_box)
        self.ratio_spin.setRange(0.0, 0.99)
        self.ratio_spin.setSingleStep(0.05)
        self.ratio_spin.setDecimals(3)
        self.ratio_spin.valueChanged.connect(self._on_ratio_changed)

        self.nz_layers_spin = QSpinBox(lat_box)
        self.nz_layers_spin.setRange(2, 64)
        self.nz_layers_spin.valueChanged.connect(self._on_nz_layers_changed)

        form.addRow(QLabel("Mode"),       self.mode_combo)
        form.addRow(QLabel("N points"),   self.n_points_spin)
        form.addRow(QLabel("Ratio"),      self.ratio_spin)
        form.addRow(QLabel("Nz layers"),  self.nz_layers_spin)

        outer.addWidget(lat_box)

        # =================================================================
        # Orientation section (SPEC §6)
        # =================================================================
        orient_box = QGroupBox("Orientation", self)
        ov = QVBoxLayout(orient_box)

        # 2D row: single Z angle.
        self._row_2d = QWidget(orient_box)
        row_2d_layout = QFormLayout(self._row_2d)
        self.z_angle_spin = QDoubleSpinBox(self._row_2d)
        self.z_angle_spin.setRange(-180.0, 180.0)
        self.z_angle_spin.setSingleStep(1.0)
        self.z_angle_spin.setDecimals(2)
        self.z_angle_spin.setSuffix("°")
        self.z_angle_spin.editingFinished.connect(self._on_z_angle_committed)
        row_2d_layout.addRow(QLabel("Z (degrees)"), self.z_angle_spin)
        ov.addWidget(self._row_2d)

        # 3D row: Euler XYZ spinboxes.
        self._row_3d = QWidget(orient_box)
        row_3d_form = QFormLayout(self._row_3d)
        self.euler_spins: dict[str, QDoubleSpinBox] = {}
        for axis in ("X", "Y", "Z"):
            sb = QDoubleSpinBox(self._row_3d)
            sb.setRange(-180.0, 180.0)
            sb.setSingleStep(1.0)
            sb.setDecimals(2)
            sb.setSuffix("°")
            sb.editingFinished.connect(self._on_euler_committed)
            sb.setToolTip("Applied in XYZ extrinsic order (X first, then Y, then Z)")
            row_3d_form.addRow(QLabel(axis), sb)
            self.euler_spins[axis] = sb
        ov.addWidget(self._row_3d)

        # 3D-only preset buttons row.
        self._preset_row = QWidget(orient_box)
        preset_layout = QGridLayout(self._preset_row)
        preset_layout.setContentsMargins(0, 0, 0, 0)
        self.preset_buttons: dict[str, QPushButton] = {}
        for col, name in enumerate(("Top", "Front", "Side", "Reset")):
            btn = QPushButton(name, self._preset_row)
            btn.clicked.connect(lambda _checked=False, n=name: self._on_preset_clicked(n))
            preset_layout.addWidget(btn, 0, col)
            self.preset_buttons[name] = btn
        ov.addWidget(self._preset_row)

        # Flip button — works in both 2D and 3D modes.
        flip_row = QWidget(orient_box)
        flip_layout = QHBoxLayout(flip_row)
        flip_layout.setContentsMargins(0, 0, 0, 0)
        self.flip_button = QPushButton("Flip", flip_row)
        self.flip_button.setCheckable(True)
        self.flip_button.toggled.connect(self._on_flip_toggled)
        flip_layout.addWidget(self.flip_button)
        flip_layout.addStretch(1)
        ov.addWidget(flip_row)

        outer.addWidget(orient_box)
        outer.addStretch(1)

        self.refresh_from_lattice()

    # =====================================================================
    # public API
    # =====================================================================

    @property
    def lattice(self):
        return self._lattice

    def set_lattice(self, lattice):
        """Re-bind to a new Lattice instance (e.g. after File → Open)."""
        self._lattice = lattice
        self.refresh_from_lattice()

    def refresh_from_lattice(self):
        """Pull current values from the lattice into the widgets without
        re-emitting any change signal."""
        self._suspend = True
        try:
            idx = self.mode_combo.findData(self._lattice.mode)
            if idx >= 0:
                self.mode_combo.setCurrentIndex(idx)
            self.n_points_spin.setValue(int(self._lattice.n_points))
            self.ratio_spin.setValue(float(self._lattice.ratio))
            self.nz_layers_spin.setValue(int(self._lattice.nz_layers))

            self._update_orientation_visibility()
            self._sync_orientation_widgets()

            self.flip_button.setChecked(bool(self._lattice.flipped))
        finally:
            self._suspend = False

    # =====================================================================
    # parameter change handlers (lattice section)
    # =====================================================================

    def _emit_param(self, field: str, old, new) -> None:
        if self._suspend:
            return
        if old == new:
            return
        self.parameterChanged.emit(field, old, new)

    def _on_mode_changed(self, _idx):
        new_value = self.mode_combo.currentData()
        self._emit_param("mode", self._lattice.mode, new_value)

    def _on_n_points_changed(self, value):
        self._emit_param("n_points", int(self._lattice.n_points), int(value))

    def _on_ratio_changed(self, value):
        self._emit_param("ratio", float(self._lattice.ratio), float(value))

    def _on_nz_layers_changed(self, value):
        self._emit_param("nz_layers", int(self._lattice.nz_layers), int(value))

    # =====================================================================
    # orientation handlers (SPEC §6)
    # =====================================================================

    def _update_orientation_visibility(self) -> None:
        is_2d = self._lattice.mode in _2D_MODES
        self._row_2d.setVisible(is_2d)
        self._row_3d.setVisible(not is_2d)
        self._preset_row.setVisible(not is_2d)

    def _sync_orientation_widgets(self) -> None:
        """Read lattice.rigid_rotation back into the spinboxes. Always
        decompose as XYZ extrinsic for consistency between 2D (only Z
        meaningful) and 3D (all three).

        The XYZ Euler decomposition hits a singularity at the canonical
        90°-about-X / 90°-about-Y orientations (e.g. the "Front" / "Side"
        preset buttons). scipy emits a UserWarning in that case and
        sets the third angle to zero — fine for display, so we silence
        it explicitly rather than letting it leak into test output."""
        import warnings
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                x, y, z = self._lattice.rigid_rotation.as_euler("xyz", degrees=True)
        except Exception:
            x = y = z = 0.0
        if self._lattice.mode in _2D_MODES:
            # In 2D modes only Z is meaningful — but if the rotation was
            # set to something else (e.g. before the user switched modes)
            # we still display Z so they can see/correct it.
            self.z_angle_spin.setValue(float(z))
        else:
            self.euler_spins["X"].setValue(float(x))
            self.euler_spins["Y"].setValue(float(y))
            self.euler_spins["Z"].setValue(float(z))

    def _emit_rotation(self, new_rotation: Rotation) -> None:
        if self._suspend:
            return
        old = self._lattice.rigid_rotation
        # Compare as quaternion to avoid Euler ambiguity.
        if _rotations_close(old, new_rotation):
            return
        self.rotationChangeRequested.emit(old, new_rotation)

    def _on_z_angle_committed(self) -> None:
        if self._suspend:
            return
        new_z = float(self.z_angle_spin.value())
        new_rot = Rotation.from_euler("xyz", [0.0, 0.0, new_z], degrees=True)
        self._emit_rotation(new_rot)

    def _on_euler_committed(self) -> None:
        if self._suspend:
            return
        x = float(self.euler_spins["X"].value())
        y = float(self.euler_spins["Y"].value())
        z = float(self.euler_spins["Z"].value())
        new_rot = Rotation.from_euler("xyz", [x, y, z], degrees=True)
        self._emit_rotation(new_rot)

    def _on_preset_clicked(self, name: str) -> None:
        if self._suspend:
            return
        new_rot = PRESET_ROTATIONS[name]
        self._emit_rotation(new_rot)

    def _on_flip_toggled(self, checked: bool) -> None:
        if self._suspend:
            return
        old = bool(self._lattice.flipped)
        new = bool(checked)
        if old == new:
            return
        self.flipChangeRequested.emit(old, new)


def _rotations_close(a: Rotation, b: Rotation, tol: float = 1e-9) -> bool:
    import numpy as np
    qa = np.asarray(a.as_quat())
    qb = np.asarray(b.as_quat())
    # Quaternion equivalence: q ~ -q (both encode the same rotation).
    return bool(np.linalg.norm(qa - qb) < tol or np.linalg.norm(qa + qb) < tol)

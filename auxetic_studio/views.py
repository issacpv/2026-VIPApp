"""View widgets for the central QStackedWidget.

View2D — pyqtgraph PlotWidget with a background grid, a scatter of
lattice points, and (when edit mode is on) draggable point handles
backed by a custom ``DraggablePointsItem`` ScatterPlotItem subclass.

View3D — pyvistaqt QtInteractor showing the STL mesh produced by
Lattice.to_stl() into a temp file.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QWidget, QVBoxLayout

import pyvista as pv

try:
    from pyvistaqt import QtInteractor
    _PYVISTAQT_AVAILABLE = True
except Exception:  # pragma: no cover - import-time platform issues
    QtInteractor = None
    _PYVISTAQT_AVAILABLE = False


# Edit-mode visual styling.
_NORMAL_SIZE   = 10.0
_HOVER_SIZE    = 13.0
_SELECTED_SIZE = 14.0

_NORMAL_BRUSH   = pg.mkBrush(30, 100, 200, 200)
_HOVER_BRUSH    = pg.mkBrush(255, 180, 60, 230)
_SELECTED_BRUSH = pg.mkBrush(220, 60, 60, 230)
_NORMAL_PEN     = pg.mkPen("k", width=0.8)

# Snap step for Shift-drag (lattice space).
_SNAP_STEP = 0.05


def _snap(value: float) -> float:
    return round(value / _SNAP_STEP) * _SNAP_STEP


class DraggablePointsItem(pg.ScatterPlotItem):
    """A ScatterPlotItem with hover / click / drag handlers gated by an
    ``edit_enabled`` flag.

    Emits index-based signals only — coordinate transforms, snap-to-
    grid policy, and lattice mutation all happen in ``View2D`` /
    ``MainWindow`` so this class stays a thin Qt-event adapter.
    """

    sigPointClicked     = pyqtSignal(int)
    sigPointDragStart   = pyqtSignal(int)
    sigPointDragLive    = pyqtSignal(int, float, float, bool)  # idx, x, y, snap
    sigPointDragFinish  = pyqtSignal(int, float, float, bool)  # idx, x, y, snap
    sigHoverChanged     = pyqtSignal(int)                      # -1 if no hover

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._edit_enabled  = False
        self._drag_index    = -1
        self._hover_index   = -1

        # Default: don't intercept any mouse buttons (ViewBox pans, etc.).
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    # ------------------------------------------------------------------

    def setEditEnabled(self, enabled: bool) -> None:
        if self._edit_enabled == enabled:
            return
        self._edit_enabled = enabled
        self.setAcceptHoverEvents(enabled)
        self.setAcceptedMouseButtons(
            Qt.MouseButton.LeftButton if enabled else Qt.MouseButton.NoButton
        )
        if not enabled:
            if self._hover_index != -1:
                self._hover_index = -1
                self.sigHoverChanged.emit(-1)
            self._drag_index = -1

    # ------------------------------------------------------------------

    def _index_at(self, pos) -> int:
        pts = self.pointsAt(pos)
        return int(pts[0].index()) if pts else -1

    def mouseClickEvent(self, ev):
        if not self._edit_enabled or ev.button() != Qt.MouseButton.LeftButton:
            ev.ignore(); return
        idx = self._index_at(ev.pos())
        if idx < 0:
            ev.ignore(); return
        ev.accept()
        self.sigPointClicked.emit(idx)

    def mouseDragEvent(self, ev):
        if not self._edit_enabled or ev.button() != Qt.MouseButton.LeftButton:
            ev.ignore(); return

        if ev.isStart():
            idx = self._index_at(ev.buttonDownPos())
            if idx < 0:
                self._drag_index = -1
                ev.ignore(); return
            self._drag_index = idx
            ev.accept()
            self.sigPointDragStart.emit(idx)
            return

        if self._drag_index < 0:
            ev.ignore(); return

        ev.accept()
        pos = ev.pos()
        x, y = float(pos.x()), float(pos.y())
        snap = bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)

        if ev.isFinish():
            idx = self._drag_index
            self._drag_index = -1
            self.sigPointDragFinish.emit(idx, x, y, snap)
        else:
            self.sigPointDragLive.emit(self._drag_index, x, y, snap)

    def hoverEvent(self, ev):
        if not self._edit_enabled:
            return
        if ev.isExit():
            if self._hover_index != -1:
                self._hover_index = -1
                self.sigHoverChanged.emit(-1)
            return
        idx = self._index_at(ev.pos())
        if idx != self._hover_index:
            self._hover_index = idx
            self.sigHoverChanged.emit(idx)


class View2D(QWidget):
    """2-D scatter of lattice points over a grid.

    In edit mode, exposes ``selected_index`` and emits:
    - ``pointSelected(int)`` on click
    - ``pointMoveCompleted(int, ndarray, ndarray)`` on drag-release
      (old + new positions in lattice space)
    """

    pointSelected       = pyqtSignal(int)
    pointMoveCompleted  = pyqtSignal(int, object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setAspectLocked(True)
        self.plot.setBackground("w")
        self.plot.setLabel("bottom", "x")
        self.plot.setLabel("left", "y")

        self._scatter = DraggablePointsItem(
            size=_NORMAL_SIZE,
            brush=_NORMAL_BRUSH,
            pen=_NORMAL_PEN,
        )
        self._scatter.sigPointClicked.connect(self._on_point_clicked)
        self._scatter.sigPointDragStart.connect(self._on_drag_start)
        self._scatter.sigPointDragLive.connect(self._on_drag_live)
        self._scatter.sigPointDragFinish.connect(self._on_drag_finish)
        self._scatter.sigHoverChanged.connect(self._on_hover_changed)

        self.plot.addItem(self._scatter)
        layout.addWidget(self.plot)

        self._lattice         = None
        self._edit_mode       = False
        self.selected_index   = -1
        self._hover_index     = -1
        self._drag_old_pos    = None  # 2-vector captured at drag start

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_lattice(self, lattice) -> None:
        self._lattice = lattice
        if self.selected_index >= len(lattice.points):
            self.selected_index = -1
        if self._hover_index >= len(lattice.points):
            self._hover_index = -1
        self._refresh_visuals()
        self._auto_range()

    def set_edit_mode(self, on: bool) -> None:
        self._edit_mode = bool(on)
        self._scatter.setEditEnabled(self._edit_mode)
        if not self._edit_mode:
            self.selected_index = -1
            self._hover_index = -1
        self._refresh_visuals()

    @property
    def edit_mode(self) -> bool:
        return self._edit_mode

    # ------------------------------------------------------------------
    # Scatter handlers
    # ------------------------------------------------------------------

    def _on_point_clicked(self, idx: int) -> None:
        self.selected_index = idx
        self._refresh_visuals()
        self.pointSelected.emit(idx)

    def _on_drag_start(self, idx: int) -> None:
        if self._lattice is None:
            return
        # Record the exact CANONICAL starting position from the lattice
        # (not the event position) so undo restores the precise prior
        # coord regardless of the current world transform.
        self._drag_old_pos = self._lattice.points[idx, :2].astype(float).copy()
        self.selected_index = idx
        self._refresh_visuals()

    def _on_drag_live(self, idx: int, x: float, y: float, snap: bool) -> None:
        if snap:
            x, y = _snap(x), _snap(y)
        # Drag positions are in WORLD space (the view renders transformed
        # points). The visual override stays in world space too — we
        # don't inverse-transform until the drag finishes.
        self._refresh_visuals(drag_override=(idx, x, y))

    def _on_drag_finish(self, idx: int, x: float, y: float, snap: bool) -> None:
        if snap:
            x, y = _snap(x), _snap(y)
        # The drag end position is in WORLD space (after world_transform).
        # The lattice stores CANONICAL points, so inverse-transform here
        # before pushing the move command.
        new_canonical = self.world_to_canonical_2d(x, y)
        old = (self._drag_old_pos.copy()
               if self._drag_old_pos is not None
               else self._lattice.points[idx, :2].astype(float).copy())
        new = np.array(new_canonical, dtype=float)
        self._drag_old_pos = None
        self.pointMoveCompleted.emit(idx, old, new)

    def world_to_canonical_2d(self, x_world: float, y_world: float) -> tuple[float, float]:
        """Inverse the lattice's world_transform to recover canonical
        coordinates from a position drawn in the (transformed) 2D view.
        Used by the edit drag handler so a user dragging a rotated
        point still ends up storing the right canonical coordinate.

        Returns (x, y) — z is dropped since 2D modes store 2-vectors."""
        if self._lattice is None:
            return float(x_world), float(y_world)
        M_inv = np.linalg.inv(self._lattice.world_transform())
        p = M_inv @ np.array([x_world, y_world, 0.0, 1.0])
        return float(p[0]), float(p[1])

    def _on_hover_changed(self, idx: int) -> None:
        if idx == self._hover_index:
            return
        self._hover_index = idx
        self._refresh_visuals()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _refresh_visuals(self, drag_override=None) -> None:
        """Re-set the scatter data with current per-point styling.

        Points are rendered in WORLD space (after ``world_transform``)
        per SPEC §6 — so a rotated lattice actually appears rotated.
        Edit-mode drags record canonical coordinates by inverse-
        transforming the drag end position; see ``_on_drag_finish``.

        ``drag_override`` is ``(idx, x, y)`` when a drag is in progress —
        the dragged point's position (in world coords) is overridden
        visually only and the lattice is left untouched until
        ``_on_drag_finish``."""
        if self._lattice is None:
            return
        # Use transformed_points so rotation is visible.
        pts = np.asarray(self._lattice.transformed_points(), dtype=float)
        n = len(pts)
        if n == 0:
            self._scatter.setData([], [])
            return

        xs = pts[:, 0].astype(float).copy()
        ys = pts[:, 1].astype(float).copy() if pts.shape[1] > 1 else np.zeros(n)

        sizes   = np.full(n, _NORMAL_SIZE)
        brushes = [_NORMAL_BRUSH] * n

        if drag_override is not None:
            di, dx, dy = drag_override
            if 0 <= di < n:
                xs[di] = dx
                ys[di] = dy
                sizes[di]   = _SELECTED_SIZE
                brushes[di] = _SELECTED_BRUSH
        elif self._edit_mode:
            if 0 <= self._hover_index < n and self._hover_index != self.selected_index:
                sizes[self._hover_index]   = _HOVER_SIZE
                brushes[self._hover_index] = _HOVER_BRUSH
            if 0 <= self.selected_index < n:
                sizes[self.selected_index]   = _SELECTED_SIZE
                brushes[self.selected_index] = _SELECTED_BRUSH

        self._scatter.setData(
            x=xs, y=ys, size=sizes, brush=brushes, pen=_NORMAL_PEN,
        )

    def _auto_range(self) -> None:
        if self._lattice is None:
            return
        # Use transformed_points so the view fits the lattice in its
        # current oriented frame.
        pts = self._lattice.transformed_points()
        if len(pts) == 0:
            return
        xs = pts[:, 0]
        ys = pts[:, 1] if pts.shape[1] > 1 else np.zeros(len(pts))
        x_min, x_max = float(xs.min()), float(xs.max())
        y_min, y_max = float(ys.min()), float(ys.max())
        pad = 0.1 * max(x_max - x_min, y_max - y_min, 1e-3)
        self.plot.setXRange(x_min - pad, x_max + pad, padding=0)
        self.plot.setYRange(y_min - pad, y_max + pad, padding=0)


class View3D(QWidget):
    """3-D viewer that loads the STL mesh emitted by ``Lattice.to_stl()``.

    Rotation handling: per SPEC §6, the rigid rotation is applied to the
    actor via ``vtkActor.SetUserTransform()`` — NOT baked into the mesh.
    Baking would force a full STL re-export on every rotation change
    and kill interactivity. The STL on disk is rendered in canonical
    frame; the actor's user transform applies world_transform on top.

    Note: ``Lattice.to_stl()`` itself applies world_transform to the
    written file too (per SPEC §9 export policy), so we save the STL
    with rotation TEMPORARILY suppressed (saving canonical points) and
    rotate the actor afterward. This keeps the viewer interactive while
    still letting File→Export emit oriented geometry.

    The VTK render-window initialisation that backs ``QtInteractor`` can
    fail under the headless Qt platforms used in CI/tests (e.g. an access
    violation on Windows when ``QT_QPA_PLATFORM=offscreen``). When that
    happens the viewer falls back to an empty placeholder — the rest of
    the shell still works, just without 3D rendering.
    """

    def __init__(self, parent=None, *, force_placeholder: bool = False):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.interactor = None
        self._mesh_actor = None
        self._tmp_stl_path = os.path.join(
            tempfile.gettempdir(), "auxetic_studio_view3d.stl"
        )

        if force_placeholder or not _PYVISTAQT_AVAILABLE:
            return

        try:
            self.interactor = QtInteractor(self)
            layout.addWidget(self.interactor.interactor)
        except Exception:
            # VTK / Qt platform mismatch — leave the widget empty.
            self.interactor = None

    def update_lattice(self, lattice):
        if self.interactor is None:
            return
        try:
            # Save STL in canonical frame (suppress rotation), then
            # apply rotation via the actor — see class docstring.
            saved_rotation = lattice.rigid_rotation
            saved_flipped  = lattice.flipped
            try:
                from scipy.spatial.transform import Rotation as _R
                lattice.rigid_rotation = _R.identity()
                lattice.flipped = False
                lattice.to_stl(self._tmp_stl_path, verbose=False)
            finally:
                lattice.rigid_rotation = saved_rotation
                lattice.flipped = saved_flipped
            mesh = pv.read(self._tmp_stl_path)
        except Exception:
            return

        if self._mesh_actor is not None:
            try:
                self.interactor.remove_actor(self._mesh_actor)
            except Exception:
                pass
            self._mesh_actor = None

        try:
            self._mesh_actor = self.interactor.add_mesh(
                mesh, color="lightsteelblue", show_edges=False, smooth_shading=True
            )
            self._apply_user_transform(lattice)
            self.interactor.reset_camera()
        except Exception:
            self._mesh_actor = None

    def _apply_user_transform(self, lattice) -> None:
        """Push ``lattice.world_transform()`` onto the mesh actor as a
        VTK user transform — applied at render time, no mesh data
        touched."""
        if self._mesh_actor is None:
            return
        try:
            import vtk
        except Exception:
            return
        M = lattice.world_transform()
        vtk_mat = vtk.vtkMatrix4x4()
        for i in range(4):
            for j in range(4):
                vtk_mat.SetElement(i, j, float(M[i, j]))
        transform = vtk.vtkTransform()
        transform.SetMatrix(vtk_mat)
        try:
            self._mesh_actor.SetUserTransform(transform)
        except Exception:
            pass

    def close(self):
        if self.interactor is not None:
            try:
                self.interactor.close()
            except Exception:
                pass
        super().close()

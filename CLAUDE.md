# Auxetic Lattice Studio — Project Conventions

## Source of truth
The geometry pipeline lives in the `auxetic/` package:
- `auxetic/geometry.py` — point generation, triangulation, hub detection, mesh assembly
- `auxetic/tiles.py` — kirigami tile collection and constraint building
- `auxetic/export.py` — all writers
- `auxetic/lattice.py` — the `Lattice` class

The original script `data/grid/displayAuxeticV20.py` is preserved as a
reference for regression testing only. Do not modify it. Do not import
from it in new code. If you need to understand a convention, read the
package; if the package and the script disagree, the script is correct
and the package is the bug.

Always run `pytest tests/test_regression.py` before committing changes
to anything in `auxetic/`.

This script is the source of truth for:
- Point generation and triangulation (modes 1–6)
- Hub detection (`is_central_hub`) and truncated cuboctahedron sizing
- Tile ordering, convex ring ordering, Newell normals
- Kirigami tile collection and constraint building
- STL/OBJ/SCAD export

A refactor into an `auxetic/` package is planned but has not happened yet.
Until it does, treat `displayAuxeticV20.py` as the canonical reference.

## Before touching geometry code
Always read `data/grid/displayAuxeticV20.py` end-to-end before writing
or modifying anything related to the systems listed above. Do not
reimplement these conventions from scratch. If existing logic seems
wrong, flag it and propose a change — do not silently rewrite with
different conventions.

When the refactor happens, update this file to point at the new module
paths instead.

## Coordinate conventions (from displayAuxeticV20.py)
- Points are stored in lattice space, range [0, 1] per axis
- 2D modes (1, 4) store points as Nx2; 3D modes (3, 6) store as Nx3
- Modes 2 and 5 are 2D points extruded into `nz_layers` z-layers at render time
- A "hub" is a lattice point; "tiles" are the polygonal faces collected around it
- Central hubs (the `is_central_hub` test, requiring all 8 octants populated)
  get a truncated cuboctahedron solid; other hubs get extruded polygons
- Module-level constants at the top of the script (`mode`, `n_points`, `ratio`,
  `nz_layers`, etc.) are the current configuration interface — preserve these
  names if you wrap the script in a class

## Two distinct rotation concepts — do not conflate
1. **Rigid lattice rotation** — rotates the entire structure in world
   space relative to gravity/load direction. Used for the "flip" button
   and orientation optimization.
2. **Joint rotation** — internal degree of freedom of the kirigami
   mechanism (the 0°/45°/90°/135° bistable sweep). Used for the
   compression simulation.

These must live in separate fields and must not be combined into a
single "rotation" parameter.

## Regression safety
`displayAuxeticV20.py` produces working STL and kirigami output today.
Before any refactor lands, write a regression test that runs the script
with `mode=1, n_points=5, ratio=0.35` and `mode=6, n_points=8, ratio=0.35`
and hashes the resulting `.stl`, `vertices.txt`, and `constraints.txt`.
The refactored code must reproduce those hashes exactly.

## Regression test policy
`tests/test_regression.py` covers modes 1, 2, 4, 5, 6 against the
preserved original script. Mode 3 is intentionally skipped due to
Qhull's cross-version tetrahedron ordering instability — do not
add it without first solving the determinism problem (likely via
invariant comparison rather than byte equality).

If a regression test fails, the package is wrong, not the test.
Do not update goldens to make tests pass without explicit approval.

## Stack (planned)
- PySide6 for GUI, PyVistaQt for 3D view, pyqtgraph for 2D editor
- numpy/scipy only for numerics — no torch, no jax
- Python 3.11+

## Style
- Type hints on all new public functions
- No bare `except:` — catch specific exceptions
- Prefer dataclasses over dicts for structured data
- Match existing naming in `displayAuxeticV20.py` when extending it

## GUI architecture
The application shell lives in `auxetic_studio/`. It is a thin layer
over the `auxetic/` package — it owns no geometry logic. Every numerical
or geometric operation must go through a `Lattice` method.

If you find yourself writing geometry code in `auxetic_studio/`, stop:
it belongs in `auxetic/` and should be exposed via the `Lattice` API.
The GUI is allowed to know about Qt, PyVista, and pyqtgraph; the
package is not. This separation must hold.

Test policy: `tests/test_app.py` covers the GUI shell. The test that
exports an STL through the GUI and diffs it against the direct
`Lattice.to_stl()` call is load-bearing — it proves the GUI hasn't
silently forked the geometry pipeline. Do not delete or weaken this
test.

## Actual stack
- PyQt6 (not PySide6 as originally specified — see SPEC.md §11.2)
- PyVistaQt for 3D viewport
- pyqtgraph for 2D viewport
- numpy / scipy / numpy-stl for numerics

## Preset format
Presets are versioned. Current version: see `auxetic_studio/preset.py`.
When changing the preset schema, bump the version and add a migration
function from the previous version. Never break old presets silently.

## Conventions worth knowing

The joint angle θ has two parameterizations — see SPEC §6.2. The
simulator uses θ ∈ [-π/2, π/2] with rest at 0; the GUI and spec
language use θ ∈ [0°, 180°] with rest at 90°. The conversion happens
only at the GUI boundary. Don't introduce a third convention.

The locking criterion's "mode direction" is the bbox-change direction
of the structure under mode perturbation, not the mean per-vertex
displacement. The mean-displacement formulation is a documented dead
end (see SPEC §7.5); don't reintroduce it.
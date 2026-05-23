"""Render the 3-D rotating-tetrahedra auxetic mechanism.

Rigid equilateral triangles (capped into tetrahedra) are hinged at shared
vertices. Alternate up/down units counter-rotate by +/-theta; the centroid
lattice scales isotropically by d(theta) = 2*R*sin(30deg - theta), so the whole
structure expands equally in x and y as theta decreases -> Poisson's ratio = -1
(auxetic). Apexes alternate +z / -z to make each unit a true tetrahedron.

Outputs an animated GIF (breathing + slow spin) and a 3-panel still montage.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

L = 1.0                      # triangle edge length
R = L / np.sqrt(3.0)         # circumradius (centroid -> vertex)
H = R * 1.5                  # tetrahedron apex height above/below the base
DEG = np.pi / 180.0

C_UP = "#F28C1F"             # orange tetrahedra (apex +z)
C_DOWN = "#5A99D9"           # steel-blue tetrahedra (apex -z)

UP_ANGLES = np.array([90.0, 210.0, 330.0]) * DEG    # apex-up triangle
DOWN_ANGLES = np.array([30.0, 150.0, 270.0]) * DEG  # apex-down triangle
# Fixed lab-frame directions to the three down-neighbours of an up unit.
NEIGHBOUR_DIRS = np.array([[0.0, -1.0],
                           [np.sqrt(3) / 2, 0.5],
                           [-np.sqrt(3) / 2, 0.5]])


def spacing(theta):
    """Centroid spacing between adjacent up/down units (isotropic)."""
    return 2.0 * R * np.sin(30.0 * DEG - theta)


def triangle(center, angles, theta_sign, theta):
    a = angles + theta_sign * theta
    return np.column_stack([center[0] + R * np.cos(a),
                            center[1] + R * np.sin(a),
                            np.zeros(3)])


def tet_faces(base, apex):
    v0, v1, v2 = base
    return [[v0, v1, v2], [v0, v1, apex], [v1, v2, apex], [v2, v0, apex]]


def build(theta, span=1):
    """Return (up_polys, down_polys) face lists for the lattice at angle theta."""
    d = spacing(theta)
    L1 = np.array([d * np.sqrt(3), 0.0])
    L2 = np.array([d * np.sqrt(3) / 2, 1.5 * d])

    up_centers = []
    for i in range(-span, span + 1):
        for j in range(-span, span + 1):
            up_centers.append(i * L1 + j * L2)
    up_centers = np.array(up_centers)

    # Down centroids = up centroid + neighbour offset; dedupe.
    seen, down_centers = set(), []
    for c in up_centers:
        for nd in NEIGHBOUR_DIRS:
            p = c + d * nd
            key = (round(p[0], 6), round(p[1], 6))
            if key not in seen:
                seen.add(key)
                down_centers.append(p)
    down_centers = np.array(down_centers)

    # Clip downs to the patch so we don't get dangling border units.
    radius = (span + 0.6) * np.linalg.norm(L1)
    down_centers = down_centers[np.linalg.norm(down_centers, axis=1) <= radius]

    up_polys, down_polys = [], []
    for c in up_centers:
        base = triangle(c, UP_ANGLES, +1, theta)
        apex = np.array([c[0], c[1], +H])
        up_polys.extend(tet_faces(base, apex))
    for c in down_centers:
        base = triangle(c, DOWN_ANGLES, -1, theta)
        apex = np.array([c[0], c[1], -H])
        down_polys.extend(tet_faces(base, apex))
    return up_polys, down_polys


def _style_axes(ax, lim):
    ax.set_box_aspect((1, 1, 0.7))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_axis_off()


def _draw(ax, theta, azim):
    ax.clear()
    up, down = build(theta, span=1)
    ax.add_collection3d(Poly3DCollection(
        up, facecolor=C_UP, edgecolor="#7a4205", linewidths=0.4, alpha=0.96))
    ax.add_collection3d(Poly3DCollection(
        down, facecolor=C_DOWN, edgecolor="#274d73", linewidths=0.4, alpha=0.96))
    lim = abs(spacing(THETA_OPEN)) * np.sqrt(3) * 1.7
    _style_axes(ax, lim)
    ax.view_init(elev=34, azim=azim)


THETA_OPEN = -18.0 * DEG     # expanded
THETA_CLOSED = 6.0 * DEG     # contracted


def make_gif(path, n=48):
    fig = plt.figure(figsize=(5.2, 5.2), dpi=110)
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")

    def frame(k):
        phase = 0.5 - 0.5 * np.cos(2 * np.pi * k / n)   # 0->1->0 ease
        theta = THETA_OPEN + (THETA_CLOSED - THETA_OPEN) * phase
        _draw(ax, theta, azim=-60 + 360 * k / n)
        ax.set_title("Rotating-tetrahedra auxetic   (v = -1)",
                     fontsize=11, color="#222", pad=2)
        return []

    anim = FuncAnimation(fig, frame, frames=n, interval=70, blit=False)
    anim.save(path, writer=PillowWriter(fps=15))
    plt.close(fig)


def make_panels(path):
    fig = plt.figure(figsize=(12, 4.4), dpi=120)
    fig.patch.set_facecolor("white")
    states = [(THETA_OPEN, "expanded"),
              (0.5 * (THETA_OPEN + THETA_CLOSED), "mid-motion"),
              (THETA_CLOSED, "contracted")]
    for idx, (theta, label) in enumerate(states, 1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        ax.set_facecolor("white")
        _draw(ax, theta, azim=-55)
        ax.set_title(f"{label}\nspacing d = {spacing(theta):.2f}",
                     fontsize=11, color="#222")
    fig.suptitle("Same lattice, one degree of freedom: it grows in BOTH "
                 "x and y at once  ->  negative Poisson's ratio",
                 fontsize=12, color="#222", y=0.04)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_panels("auxetic_tetra_panels.png")
    print("wrote auxetic_tetra_panels.png")
    make_gif("auxetic_tetra.gif")
    print("wrote auxetic_tetra.gif")

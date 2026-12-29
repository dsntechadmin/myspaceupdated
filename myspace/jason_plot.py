"""Legacy plotting entry points, using in-process Pillow GIF generation.

XX is in kpc and VV is in km/s. No galpy, shell commands, external converters,
PDF intermediates, or implicit backend selection are needed.
"""

from contextlib import contextmanager
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter
from matplotlib.patches import RegularPolygon

from .core import _data_pair


def _grid_size(gs):
    if isinstance(gs, bool) or not isinstance(gs, (int, np.integer)) or not 2 <= gs <= 512:
        raise ValueError("gs must be an integer between 2 and 512")
    return int(gs)


def _destination(path, suffix):
    path = Path(path)
    if path.suffix.lower() != suffix:
        raise ValueError(f"output must use the {suffix} extension")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def _gif_destination(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError("output already exists; choose a new filename")
    with TemporaryDirectory(prefix="myspace-") as directory:
        temporary = Path(directory) / "animation.gif"
        yield temporary
        # Exclusive creation also rejects a symlink introduced during rendering.
        with temporary.open("rb") as source, path.open("xb") as destination:
            copyfileobj(source, destination)


def save_animation(animation, output_path, *, fps=20, dpi=75):
    """Save a Matplotlib animation as a GIF without overwriting any file."""
    if not isinstance(fps, (int, float)) or not np.isfinite(fps) or not 0 < fps <= 60:
        raise ValueError("fps must be in (0, 60]")
    if not isinstance(dpi, (int, float)) or not np.isfinite(dpi) or not 1 <= dpi <= 300:
        raise ValueError("dpi must be in [1, 300]")
    path = _destination(output_path, ".gif")
    with _gif_destination(path) as temporary:
        animation.save(str(temporary), writer=PillowWriter(fps=fps), dpi=dpi)
    return path


def make_hexplot(XX, VV, gs=100, *, output_path="Hexgrid.pdf"):
    """Write 19 local velocity panels; refuse to overwrite an existing file."""
    XX, VV = _data_pair(XX, VV)
    gs = _grid_size(gs)
    path = _destination(output_path, ".pdf")
    centers = np.array(
        [
            [0, 0, 0],
            [0, 400, -400],
            [-400, 400, 0],
            [-400, 0, 400],
            [0, -400, 400],
            [400, -400, 0],
            [400, 0, -400],
            [0, 800, -800],
            [-800, 800, 0],
            [-800, 0, 800],
            [0, -800, 800],
            [800, -800, 0],
            [800, 0, -800],
            [800, 0, 0],
            [-400, 800, -400],
            [-400, -800, 400],
            [-800, 0, 0],
            [400, -800, 400],
            [400, 800, -400],
        ]
    )
    hcoord = centers[:, 0]
    vcoord = 2 * np.sin(np.radians(60)) * (centers[:, 1] - centers[:, 2]) / 3
    fig, ax = plt.subplots(figsize=(12, 12))
    try:
        ax.set_aspect("equal")
        for i, (cx, cy) in enumerate(zip(hcoord, vcoord, strict=True)):
            distance = np.hypot(XX[:, 0] - cx / 1000, XX[:, 1] - cy / 1000)
            mask = (distance < 0.2) & (np.abs(XX[:, 2]) < 0.2)
            ax.add_patch(
                RegularPolygon(
                    (cx, cy),
                    numVertices=6,
                    radius=800 / 3,
                    orientation=np.pi / 6,
                    facecolor="white",
                    edgecolor="black",
                    zorder=i * 2,
                )
            )
            ax.hist2d(
                VV[mask, 0] * 1.5 + cx,
                VV[mask, 1] * 2 - 155 + cy,
                range=[[cx - 220, cx + 220], [cy - 220, cy + 220]],
                bins=gs,
                cmin=1,
                rasterized=True,
                zorder=i * 2 + 1,
            )
        ax.set(xlim=(-1200, 1200), ylim=(-1200, 1200), xlabel="$x$ [pc]", ylabel="$y$ [pc]")
        with path.open("xb") as stream:
            fig.savefig(stream, format="pdf", bbox_inches="tight")
    finally:
        plt.close(fig)
    return path


def _write_wedges(XX, panels, path, gs, fps, frames):
    """Use an exclusively created stream so existing files/symlinks are refused."""
    if isinstance(frames, bool) or not isinstance(frames, int) or not 1 <= frames <= 360:
        raise ValueError("frames must be an integer between 1 and 360")
    if (
        isinstance(fps, bool)
        or not isinstance(fps, (int, float))
        or not np.isfinite(fps)
        or not 0 < fps <= 60
    ):
        raise ValueError("fps must be in (0, 60]")
    phi = (np.arctan2(XX[:, 1], XX[:, 0]) + np.pi) % (2 * np.pi)
    radius = np.hypot(XX[:, 0], XX[:, 1])
    radial = (radius > 0.2) & (radius < 0.5) & (np.abs(XX[:, 2]) < 0.2)
    fig, axes = plt.subplots(2, 2, figsize=(8, 8), layout="constrained")
    writer = PillowWriter(fps=fps)
    try:
        with _gif_destination(path) as temporary, writer.saving(fig, str(temporary), dpi=75):
            for frame in range(frames):
                left = frame * 2 * np.pi / frames
                mask = radial & (((phi - left) % (2 * np.pi)) < np.pi / 6)
                for ax in axes.flat:
                    ax.clear()
                axes[0, 0].hist2d(
                    XX[mask, 0], XX[mask, 1], bins=gs, range=[[-0.5, 0.5], [-0.5, 0.5]], cmin=1
                )
                axes[0, 0].set(xlabel="$x$ [kpc]", ylabel="$y$ [kpc]", title="Selected area")
                for ax, (values, i, j, title) in zip(axes.flat[1:], panels, strict=True):
                    ax.hist2d(
                        values[mask, i],
                        values[mask, j],
                        bins=gs,
                        range=[[-125, 125], [-125, 125]],
                        cmin=1,
                    )
                    ax.set(
                        xlabel=f"$v_{'xyz'[i]}$ [km/s]",
                        ylabel=f"$v_{'xyz'[j]}$ [km/s]",
                        title=title,
                    )
                writer.grab_frame()
    finally:
        plt.close(fig)
    return path


def make_before_after_animations(
    XX, VV, tensors, myspace, gs=150, *, output_dir=".", fps=20, frames=36
):
    """Write Before-sfbil.gif and After-sfbil.gif; return their paths.

    The old per-frame PDF outputs are no longer created. Existing files are
    never replaced; use a fresh directory for another run.
    """
    XX, VV = _data_pair(XX, VV)
    gs = _grid_size(gs)
    corrected = np.asarray(myspace.get_model_v(VV, XX, tensors=tensors))
    paths = [
        _destination(Path(output_dir) / name, ".gif")
        for name in ("Before-sfbil.gif", "After-sfbil.gif")
    ]
    if any(path.exists() or path.is_symlink() for path in paths):
        raise FileExistsError("animation output already exists; choose a new output directory")
    for path, values in zip(paths, (VV, corrected), strict=True):
        panels = [(values, i, j, "Velocity distribution") for i, j in ((0, 1), (0, 2), (1, 2))]
        _write_wedges(XX, panels, path, gs, fps, frames)
    return tuple(paths)


def make_corrections_animation(
    XX, VV, tensorsx, myspacex, tensorsxv, myspacexv, gs=150, *, output_dir=".", fps=20, frames=36
):
    """Write orders.gif comparing uncorrected, x and xv-corrected velocities."""
    XX, VV = _data_pair(XX, VV)
    gs = _grid_size(gs)
    fixed_x = np.asarray(myspacex.get_model_v(VV, XX, tensors=tensorsx))
    fixed_xv = np.asarray(myspacexv.get_model_v(VV, XX, tensors=tensorsxv))
    panels = [
        (VV, 0, 1, "Original"),
        (fixed_x, 0, 1, "x correction"),
        (fixed_xv, 0, 1, "xv correction"),
    ]
    path = _destination(Path(output_dir) / "orders.gif", ".gif")
    return _write_wedges(XX, panels, path, gs, fps, frames)

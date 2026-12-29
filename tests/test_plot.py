import astropy.coordinates as coord
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from myspace import MySpace
from myspace.jason_plot import (
    make_before_after_animations,
    make_corrections_animation,
    make_hexplot,
    save_animation,
)
from myspace.plot import WedgeAnimation


@pytest.fixture
def points():
    angle = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    x = np.column_stack([0.3 * np.cos(angle), 0.3 * np.sin(angle), np.zeros(120)])
    v = np.random.default_rng(42).normal(0, 20, size=(120, 3))
    return x, v


def test_empty_wedges_and_supplied_axes(points):
    x, v = points
    w = WedgeAnimation(
        np.linspace(-500, 500, 12) * u.pc,
        np.linspace(-1, 1, 12) * u.km / u.s,
        wedge_step=10 * u.deg,
    )
    fig, axes = plt.subplots(2, 2)
    result_fig, _, animate, init = w._animate_helper(
        x.T * 1000,
        [v[:, [0, 1]].T, v[:, [0, 2]].T, v[:, [1, 2]].T],
        axes=axes,
        R_lim=[10, 20] * u.pc,
    )
    assert result_fig is fig
    assert len(init()) == 4
    animate(35)
    fig.canvas.draw()
    plt.close(fig)


def test_wraparound_selection():
    angles = np.array([355, 5, 100]) * np.pi / 180
    x = np.array([np.cos(angles), np.sin(angles), np.zeros(3)])
    v = np.zeros((3, 2, 3))
    w = WedgeAnimation(
        np.linspace(-2, 2, 5) * u.pc,
        np.linspace(-2, 2, 5) * u.km / u.s,
        wedge_step=10 * u.deg,
        wedge_size=20 * u.deg,
    )
    fig, _, animate, _ = w._animate_helper(x, v)
    artists = animate(35)
    assert np.asarray(artists[0].get_array()).sum() == 2
    plt.close(fig)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"wedge_step": 0 * u.deg},
        {"wedge_step": np.nan * u.deg},
        {"wedge_step": 0.01 * u.deg},
        {"wedge_size": 400 * u.deg},
        {"x_unit": u.s},
        {"x_bins": [1, 0] * u.pc},
        {"v_bins": [0, np.inf] * u.km / u.s},
    ],
)
def test_invalid_wedge_configuration(kwargs):
    opts = {"x_bins": [0, 1] * u.pc, "v_bins": [0, 1] * u.km / u.s}
    opts.update(kwargs)
    with pytest.raises(ValueError):
        WedgeAnimation(**opts)


def test_animation_interfaces(reference, points):
    x, v = points
    gal = coord.SkyCoord(
        coord.CartesianRepresentation(
            x.T * u.kpc, differentials=coord.CartesianDifferential(v.T * u.km / u.s)
        ),
        frame="galactic",
    )
    w = WedgeAnimation(np.linspace(-500, 500, 8) * u.pc, np.linspace(-100, 100, 8) * u.km / u.s)
    m = MySpace(reference)
    m.tensors = {"Aij": np.zeros((3, 3))}
    for anim in (w.make_vxyz(gal), w.make_myspace(gal, m, m)):
        assert anim is not None
        plt.close(anim._fig)


def test_outputs_no_shell_or_overwrite(reference, points, tmp_path, monkeypatch):
    import os

    def forbidden(*args, **kwargs):
        raise AssertionError("shell execution attempted")

    monkeypatch.setattr(os, "system", forbidden)
    x, v = points
    m = MySpace(reference)
    tensors = {"Aij": np.zeros((3, 3))}
    # Metacharacters are ordinary filename characters, never shell instructions.
    dest = tmp_path / "plots; literal space"
    paths = make_before_after_animations(x, v, tensors, m, gs=8, output_dir=dest, frames=2)
    other = make_corrections_animation(
        x, v, tensors, m, tensors, m, gs=8, output_dir=dest, frames=2
    )
    for path in (*paths, other):
        with Image.open(path) as image:
            assert image.format == "GIF"
            assert image.n_frames == 2
    original = paths[0].read_bytes()
    with pytest.raises(FileExistsError):
        make_before_after_animations(x, v, tensors, m, output_dir=dest, frames=1)
    assert paths[0].read_bytes() == original
    with pytest.raises(FileExistsError):
        make_corrections_animation(x, v, tensors, m, tensors, m, output_dir=dest, frames=1)
    pdf = make_hexplot(x, v, gs=8, output_path=dest / "hex.pdf")
    assert pdf.read_bytes().startswith(b"%PDF")
    with pytest.raises(FileExistsError):
        make_hexplot(x, v, gs=8, output_path=pdf)


def test_symlink_output_refused(reference, points, tmp_path):
    x, v = points
    target = tmp_path / "keep.txt"
    target.write_text("unchanged")
    (tmp_path / "orders.gif").symlink_to(target)
    m = MySpace(reference)
    t = {"Aij": np.zeros((3, 3))}
    with pytest.raises(FileExistsError):
        make_corrections_animation(x, v, t, m, t, m, gs=8, output_dir=tmp_path, frames=1)
    assert target.read_text() == "unchanged"


@pytest.mark.parametrize(
    "kwargs",
    [{"gs": 0}, {"gs": 513}, {"gs": True}, {"frames": 0}, {"frames": 361}, {"fps": np.nan}],
)
def test_invalid_animation_limits(reference, points, tmp_path, kwargs):
    x, v = points
    m = MySpace(reference)
    t = {"Aij": np.zeros((3, 3))}
    with pytest.raises(ValueError):
        make_corrections_animation(x, v, t, m, t, m, output_dir=tmp_path, **kwargs)


def test_safe_save_helper(points, tmp_path):
    x, v = points
    gal = coord.SkyCoord(
        coord.CartesianRepresentation(
            x.T * u.kpc, differentials=coord.CartesianDifferential(v.T * u.km / u.s)
        ),
        frame="galactic",
    )
    w = WedgeAnimation(
        np.linspace(-500, 500, 8) * u.pc,
        np.linspace(-100, 100, 8) * u.km / u.s,
        wedge_step=180 * u.deg,
    )
    animation = w.make_vxyz(gal)
    try:
        output = save_animation(animation, tmp_path / "safe.gif", dpi=25)
        assert output.stat().st_size > 0
        with pytest.raises(FileExistsError):
            save_animation(animation, output)
        for kwargs in ({"fps": 0}, {"dpi": 301}):
            with pytest.raises(ValueError):
                save_animation(animation, tmp_path / "invalid.gif", **kwargs)
        with pytest.raises(ValueError, match="extension"):
            save_animation(animation, tmp_path / "not-a-gif.mp4")
    finally:
        plt.close(animation._fig)


def test_invalid_data_and_axes():
    w = WedgeAnimation([0, 1] * u.pc, [0, 1] * u.km / u.s)
    x, v = np.zeros((3, 2)), np.zeros((3, 2, 2))
    with pytest.raises(ValueError, match="positions"):
        w._animate_helper(np.zeros((2, 3)), v)
    with pytest.raises(ValueError, match="R_lim"):
        w._animate_helper(x, v, R_lim=[20, 10] * u.pc)
    with pytest.raises(ValueError, match="axes"):
        w._animate_helper(x, v, axes=np.zeros((2, 2)))
    first, ax1 = plt.subplots(2, 2)
    second, ax2 = plt.subplots(2, 2)
    ax1[1, 1] = ax2[1, 1]
    with pytest.raises(ValueError, match="same figure"):
        w._animate_helper(x, v, axes=ax1)
    plt.close(first)
    plt.close(second)
    with pytest.raises(ValueError, match="edge array"):
        WedgeAnimation(np.ones((3, 4)) * u.pc, [0, 1] * u.km / u.s)

"""Optional Matplotlib plotting; importing this module does not change backends."""

import astropy.coordinates as coord
import astropy.units as u
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from .core import _finite_array


def _bins(values, unit, name):
    edges = _finite_array(u.Quantity(values).to_value(unit), name)
    if edges.ndim not in (1, 2) or (edges.ndim == 2 and edges.shape[0] != 2):
        raise ValueError(f"{name} must contain one edge array or two equal-length edge arrays")
    if not 2 <= edges.shape[-1] <= 1001 or np.any(np.diff(edges, axis=-1) <= 0):
        raise ValueError(f"{name} must have 2 to 1001 strictly increasing edges per axis")
    return edges


def _log_norm(histograms):
    return mpl.colors.LogNorm(vmin=0.8, vmax=max(1.0, *(float(h.max()) for h in histograms)))


class WedgeAnimation:
    """Animate position/velocity distributions in angular wedges.

    Bin edges and positions carry Astropy units. Angles must be finite; the
    step must generate no more than 720 frames. Built-in colormaps avoid an
    implicit dependency on gala. Returned animations do not write files.
    """

    def __init__(
        self,
        x_bins,
        v_bins,
        wedge_size=20 * u.deg,
        wedge_step=5 * u.deg,
        x_unit=u.pc,
        v_unit=u.km / u.s,
    ):
        self.x_unit, self.v_unit = u.Unit(x_unit), u.Unit(v_unit)
        if not self.x_unit.is_equivalent(u.m) or not self.v_unit.is_equivalent(u.m / u.s):
            raise ValueError("x_unit and v_unit must be length and velocity units")
        self._x_bins = _bins(x_bins, self.x_unit, "x_bins")
        self._v_bins = _bins(v_bins, self.v_unit, "v_bins")
        size = u.Quantity(wedge_size).to_value(u.deg)
        step = u.Quantity(wedge_step).to_value(u.deg)
        if not np.isscalar(size) or not np.isfinite(size) or not 0 < size <= 360:
            raise ValueError("wedge_size must be in (0, 360] degrees")
        if not np.isscalar(step) or not np.isfinite(step) or not 0.5 <= step <= 360:
            raise ValueError("wedge_step must be in [0.5, 360] degrees (at most 720 frames)")
        self._wedge_iter = [(left, left + size) for left in np.arange(0, 360, step)]

    def _animate_helper(self, X, V, axes=None, R_lim=None):
        X = _finite_array(X, "positions")
        V = _finite_array(V, "velocity panels")
        if X.ndim != 2 or X.shape[0] != 3 or V.shape != (3, 2, X.shape[1]):
            raise ValueError("positions must have shape (3, N); velocity panels (3, 2, N)")
        radius = np.hypot(X[0], X[1])
        phi = coord.Angle(np.arctan2(X[1], X[0]) * u.rad).wrap_at(360 * u.deg).degree
        radial_mask = np.ones(X.shape[1], dtype=bool)
        if R_lim is not None:
            limits = _finite_array(u.Quantity(R_lim).to_value(self.x_unit), "R_lim")
            if limits.shape != (2,) or limits[0] < 0 or limits[0] >= limits[1]:
                raise ValueError("R_lim must contain increasing, nonnegative radial limits")
            radial_mask = (radius > limits[0]) & (radius <= limits[1])
        if axes is None:
            fig, axes = plt.subplots(2, 2, figsize=(10, 9.1), layout="constrained")
        else:
            axes = np.asarray(axes, dtype=object)
            if axes.shape != (2, 2) or any(not isinstance(ax, mpl.axes.Axes) for ax in axes.flat):
                raise ValueError("axes must be a (2, 2) array of Matplotlib axes")
            fig = axes[0, 0].figure
            if any(ax.figure is not fig for ax in axes.flat):
                raise ValueError("all axes must belong to the same figure")
        hist, xe, ye = np.histogram2d(X[0], X[1], bins=self._x_bins)
        norm = _log_norm([hist])
        axes[0, 0].pcolormesh(xe, ye, hist.T, cmap="Greys", norm=norm)
        wedge_mesh = axes[0, 0].pcolormesh(xe, ye, np.zeros_like(hist.T), cmap="magma_r", norm=norm)
        histograms = [np.histogram2d(pair[0], pair[1], bins=self._v_bins) for pair in V]
        vel_norm = _log_norm([h[0] for h in histograms])
        vel_mesh = [
            ax.pcolormesh(xe, ye, hist.T, cmap="viridis", norm=vel_norm)
            for ax, (hist, xe, ye) in zip(axes.flat[1:], histograms, strict=True)
        ]

        def animate(i):
            left, right = self._wedge_iter[i]
            # Modular selection handles wedges crossing zero and full circles.
            offset = (phi - left) % 360
            mask = (offset < right - left) & radial_mask
            hist = np.histogram2d(X[0, mask], X[1, mask], bins=self._x_bins)[0]
            wedge_mesh.set_array(hist.T.ravel())
            for pair, mesh in zip(V, vel_mesh, strict=True):
                hist = np.histogram2d(pair[0, mask], pair[1, mask], bins=self._v_bins)[0]
                mesh.set_array(hist.T.ravel())
            return [wedge_mesh, *vel_mesh]

        return fig, axes, animate, lambda: animate(0)

    def make_vxyz(self, gal, R_lim=None, axes=None):
        X = gal.cartesian.xyz.to_value(self.x_unit)
        V = gal.velocity.d_xyz.to_value(self.v_unit)
        pairs = [(0, 1), (0, 2), (1, 2)]
        fig, axes, animate, init = self._animate_helper(
            X, [(V[i], V[j]) for i, j in pairs], axes=axes, R_lim=R_lim
        )
        self._position_labels(axes)
        for ax, (i, j) in zip(axes.flat[1:], pairs, strict=True):
            ax.set_xlabel(f"$v_{'xyz'[i]}$ [{self.v_unit:latex_inline}]")
            ax.set_ylabel(f"$v_{'xyz'[j]}$ [{self.v_unit:latex_inline}]")
        return FuncAnimation(
            fig,
            animate,
            frames=len(self._wedge_iter),
            init_func=init,
            interval=20,
            blit=True,
            cache_frame_data=False,
        )

    def make_myspace(self, gal, myspace1, myspace2, R_lim=None, axes=None):
        X = gal.cartesian.xyz.to_value(self.x_unit)
        V = gal.velocity.d_xyz.to_value(self.v_unit)
        pred1 = np.asarray(myspace1.get_model_v(V.T, X.T)).T
        pred2 = np.asarray(myspace2.get_model_v(V.T, X.T)).T
        fig, axes, animate, init = self._animate_helper(
            X, [(V[0], V[1]), (pred1[0], pred1[1]), (pred2[0], pred2[1])], axes=axes, R_lim=R_lim
        )
        self._position_labels(axes)
        for ax, title in zip(axes.flat[1:], ("Original", "Model 1", "Model 2"), strict=True):
            ax.set_xlabel(f"$v_x$ [{self.v_unit:latex_inline}]")
            ax.set_ylabel(f"$v_y$ [{self.v_unit:latex_inline}]")
            ax.set_title(title)
        return FuncAnimation(
            fig,
            animate,
            frames=len(self._wedge_iter),
            init_func=init,
            interval=20,
            blit=True,
            cache_frame_data=False,
        )

    def _position_labels(self, axes):
        axes[0, 0].set_xlabel(f"$x$ [{self.x_unit:latex_inline}]")
        axes[0, 0].set_ylabel(f"$y$ [{self.x_unit:latex_inline}]")

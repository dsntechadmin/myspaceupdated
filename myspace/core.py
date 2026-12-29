"""Validated three-dimensional velocity transformations and GMM fitting."""

import warnings
from collections.abc import Mapping, Sequence
from operator import index

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from scipy.optimize import minimize


def _finite_array(value, name):
    """Accept real numeric arrays without coercing strings or objects."""
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    array = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _data_pair(positions, velocities, *, allow_empty=False):
    positions = _finite_array(positions, "positions")
    velocities = _finite_array(velocities, "velocities")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    if positions.shape != velocities.shape:
        raise ValueError("positions and velocities must have the same shape (N, 3)")
    if not allow_empty and positions.shape[0] == 0:
        raise ValueError("at least one data point is required")
    return positions, velocities


class MySpace:
    """Fit position-dependent velocity corrections to a reference GMM.

    ``gmm`` must be a fitted three-dimensional, full-covariance
    ``sklearn.mixture.GaussianMixture`` (or an object with the same numeric
    attributes). Its arrays are copied and validated. ``terms`` is a nonempty
    selection of ``x``, ``xv``, and ``xx``. Parameters always use that canonical
    order, irrespective of the order of the supplied terms.

    The ``xv`` term retains the original linearized, trace-free matrix basis;
    it is not an exact matrix exponential. The objective remains the mean
    negative reference log likelihood, without a Jacobian correction.
    This class is a local scientific tool, not a service for untrusted jobs.
    """

    def __init__(self, gmm, terms=None):
        terms = ("x",) if terms is None else terms
        if isinstance(terms, (str, bytes)) or not isinstance(terms, Sequence):
            raise ValueError("terms must be a sequence of x, xv, and/or xx")
        if not terms or any(not isinstance(t, str) or t not in ("x", "xv", "xx") for t in terms):
            raise ValueError("terms must be a nonempty selection of x, xv, and xx")
        if len(set(terms)) != len(terms):
            raise ValueError("duplicate terms are not allowed")
        self.terms = tuple(t for t in ("x", "xv", "xx") if t in terms)
        if getattr(gmm, "covariance_type", None) != "full":
            raise ValueError("gmm must use covariance_type='full'")
        try:
            self.K = index(gmm.n_components)
            self.dim = index(gmm.n_features_in_)
            self.w_k = _finite_array(gmm.weights_, "GMM weights")
            self.mu_ki = _finite_array(gmm.means_, "GMM means")
            self.C_kij = _finite_array(gmm.covariances_, "GMM covariances")
        except (AttributeError, TypeError) as exc:
            raise ValueError("gmm must be fitted before constructing MySpace") from exc
        if self.K < 1 or self.dim != 3:
            raise ValueError("gmm must have at least one component and exactly 3 features")
        if self.w_k.shape != (self.K,) or self.mu_ki.shape != (self.K, 3):
            raise ValueError("GMM weights or means have inconsistent shapes")
        if np.any(self.w_k < 0) or not np.isclose(self.w_k.sum(), 1.0, rtol=1e-7):
            raise ValueError("GMM weights must be nonnegative and sum to one")
        if self.C_kij.shape != (self.K, 3, 3):
            raise ValueError("GMM covariances must have shape (K, 3, 3)")
        if not np.allclose(self.C_kij, self.C_kij.swapaxes(1, 2), rtol=1e-10, atol=1e-12):
            raise ValueError("GMM covariances must be symmetric")
        self.C_kij = (self.C_kij + self.C_kij.swapaxes(1, 2)) / 2
        try:
            chol = np.linalg.cholesky(self.C_kij)
            self.Cinv_kij = np.linalg.inv(self.C_kij)
        except np.linalg.LinAlgError as exc:
            raise ValueError("GMM covariances must be positive definite") from exc
        self.Cinv_kij = _finite_array(self.Cinv_kij, "GMM precisions")
        self._log_const_k = 2 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(
            axis=1
        ) + 3 * np.log(2 * np.pi)
        with np.errstate(divide="ignore"):
            self._log_weights = np.log(self.w_k)
        self._allowed_terms = {
            "x": {"name": "Aij", "shape": (3, 3), "size": 9},
            "xv": {"name": "B", "shape": (8, 3), "size": 24},
            "xx": {"name": "Cijl", "shape": (3, 3, 3), "size": 18},
        }
        self._Ms = np.array(
            [
                [[0, 1, 0], [-1, 0, 0], [0, 0, 0]],
                [[0, 0, -1], [0, 0, 0], [1, 0, 0]],
                [[0, 0, 0], [0, 0, 1], [0, -1, 0]],
                [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
                [[-1, 0, 0], [0, 0, 0], [0, 0, 1]],
                [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
                [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
                [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
            ],
            dtype=np.float64,
        )
        self._p_size = sum(self._allowed_terms[t]["size"] for t in self.terms)
        self.tensors = None

    def _parameters(self, p):
        p = _finite_array(p, "parameters")
        if p.shape != (self._p_size,):
            raise ValueError(f"parameters must have shape ({self._p_size},)")
        return p

    def _unpack_p(self, p, xs=None, jax=False):
        """Unpack in canonical order; ``xs`` is retained for compatibility."""
        xp = jnp if jax else np
        p = xp.asarray(p)
        unpacked = {}
        offset = 0
        for term in self.terms:
            meta = self._allowed_terms[term]
            values = p[offset : offset + meta["size"]]
            if term == "xx":
                rows, cols = np.triu_indices(3)
                values = values.reshape(3, 6)
                tensor = xp.zeros((3, 3, 3), dtype=p.dtype)
                if jax:
                    tensor = tensor.at[:, rows, cols].set(values)
                    tensor = tensor.at[:, cols, rows].set(values)
                else:
                    tensor[:, rows, cols] = values
                    tensor[:, cols, rows] = values
            else:
                tensor = values.reshape(meta["shape"])
            unpacked[meta["name"]] = tensor
            offset += meta["size"]
        return unpacked

    def _model_v(self, v, x, tensors):
        result = jnp.asarray(v, dtype=jnp.float64)
        x = jnp.asarray(x, dtype=jnp.float64)
        if "Aij" in tensors:
            result = result + jnp.einsum("ij,nj->ni", tensors["Aij"], x)
        if "B" in tensors:
            result = result + jnp.einsum("ij,ikl,nj,nl->nk", tensors["B"], self._Ms, x, v)
        if "Cijl" in tensors:
            result = result + jnp.einsum("ijl,nj,nl->ni", tensors["Cijl"], x, x)
        return result

    def get_model_v(self, v_ni, x_ni, tensors=None):
        """Return JAX velocities for matched finite ``(N, 3)`` input arrays.

        Pass tensors as ``tensors=...`` or fit this instance first. An explicit
        mapping may contain a subset of this model's selected terms. Empty
        data arrays are supported here, but are rejected by fitting.
        """
        x, v = _data_pair(x_ni, v_ni, allow_empty=True)
        if tensors is None:
            tensors = self.tensors
        if tensors is None:
            raise ValueError("no fitted tensors; call fit() successfully first")
        if not isinstance(tensors, Mapping) or not tensors:
            raise ValueError("tensors must be a nonempty mapping")
        allowed = {self._allowed_terms[t]["name"]: self._allowed_terms[t] for t in self.terms}
        checked = {}
        for name, tensor in tensors.items():
            if name not in allowed:
                raise ValueError(f"unknown or unselected tensor: {name!r}")
            tensor = _finite_array(tensor, f"tensor {name}")
            if tensor.shape != allowed[name]["shape"]:
                raise ValueError(f"tensor {name} must have shape {allowed[name]['shape']}")
            checked[name] = tensor
        with jax.enable_x64():
            result = self._model_v(v, x, checked)
        if not np.isfinite(np.asarray(result)).all():
            raise FloatingPointError("velocity transformation produced nonfinite values")
        return result

    def _get_B(self):
        if self.tensors is None or "B" not in self.tensors:
            raise ValueError("no fitted B tensor")
        with jax.enable_x64():
            return jnp.einsum("ij,ikl->jkl", self.tensors["B"], self._Ms)

    def _objective(self, p, v, x):
        tensors = self._unpack_p(p, jax=True)
        delta = self._model_v(v, x, tensors)[:, None] - self.mu_ki[None]
        quad = jnp.einsum("nki,kij,nkj->nk", delta, self.Cinv_kij, delta)
        log_probs = -0.5 * (self._log_const_k[None] + quad) + self._log_weights[None]
        return -jnp.mean(jsp.special.logsumexp(log_probs, axis=1))

    def objective(self, p, v_ni, x_ni):
        """Validated mean negative log likelihood (scalar JAX array).

        Use ``objective_and_grad`` for automatic derivatives. This public
        validation boundary accepts concrete arrays, not JAX tracers.
        """
        x, v = _data_pair(x_ni, v_ni)
        p = self._parameters(p)
        with jax.enable_x64():
            result = self._objective(p, v, x)
        if not np.isfinite(float(result)):
            raise FloatingPointError("objective produced a nonfinite value")
        return result

    def objective_and_grad(self, p, v_ni, x_ni):
        """Return the objective and its automatic parameter gradient."""
        x, v = _data_pair(x_ni, v_ni)
        p = self._parameters(p)
        with jax.enable_x64():
            value, gradient = jax.value_and_grad(self._objective)(p, v, x)
        if not np.isfinite(float(value)) or not np.isfinite(np.asarray(gradient)).all():
            raise FloatingPointError("objective or gradient produced nonfinite values")
        return value, gradient

    def fit(self, train_x, train_v, p0=None, *, maxiter=1000, gtol=1e-6):
        """Fit with BFGS; return ``(OptimizeResult, tensors_or_None)``.

        Invalid inputs raise ``ValueError`` even under ``python -O``.
        Failed or interrupted fits clear cached tensors. ``maxiter`` bounds
        iterations, not wall-clock time or memory consumption.
        """
        self.tensors = None
        x, v = _data_pair(train_x, train_v)
        p0 = np.zeros(self._p_size) if p0 is None else self._parameters(p0)
        if isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)) or maxiter < 1:
            raise ValueError("maxiter must be a positive integer")
        if (
            isinstance(gtol, bool)
            or not isinstance(gtol, (int, float, np.number))
            or not np.isfinite(gtol)
            or gtol <= 0
        ):
            raise ValueError("gtol must be positive and finite")
        with jax.enable_x64():
            compute = jax.jit(jax.value_and_grad(self._objective))
            jx, jv = jnp.asarray(x), jnp.asarray(v)

            def evaluate(p):
                value, grad = compute(p, jv, jx)
                value, grad = float(value), np.asarray(grad, dtype=np.float64)
                if not np.isfinite(value) or not np.isfinite(grad).all():
                    raise FloatingPointError("optimization produced nonfinite values")
                return value, grad

            result = minimize(
                evaluate,
                p0,
                method="BFGS",
                jac=True,
                options={"maxiter": int(maxiter), "gtol": float(gtol)},
            )
        if result.success and np.isfinite(result.fun) and np.isfinite(result.x).all():
            self.tensors = self._unpack_p(result.x)
        else:
            result.success = False
            warnings.warn(f"fit did not converge: {result.message}", RuntimeWarning, stacklevel=2)
        return result, self.tensors

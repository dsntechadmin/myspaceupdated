"""Deterministic small example with no files, network, or object deserialization."""

import numpy as np
from sklearn.mixture import GaussianMixture

from myspace import MySpace


def main():
    rng = np.random.default_rng(42)
    local_v = rng.normal(size=(2000, 3))
    gmm = GaussianMixture(1, covariance_type="full", random_state=42).fit(local_v)
    x = rng.normal(size=(600, 3))
    distortion = np.array([[0.2, 0.04, 0], [0, -0.1, 0.02], [0.01, 0, 0.15]])
    v = rng.normal(0, 0.1, size=x.shape) + x @ distortion.T
    model = MySpace(gmm, terms=["x"])
    before = float(model.objective(np.zeros(9), v, x))
    result, tensors = model.fit(x, v)
    if not result.success or tensors is None:
        raise RuntimeError(f"example fit failed: {result.message}")
    after = float(model.objective(result.x, v, x))
    adjusted = np.asarray(model.get_model_v(v, x))
    if after >= before or not np.isfinite(adjusted).all():
        raise RuntimeError("example did not improve the objective")
    print(
        f"Fit converged in {result.nit} iterations; mean negative log likelihood {before:.6f} -> {after:.6f}"
    )
    print("Correction matrix:")
    print(tensors["Aij"])


if __name__ == "__main__":
    main()

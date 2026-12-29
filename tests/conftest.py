from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
from sklearn.mixture import GaussianMixture

matplotlib.use("Agg")


@pytest.fixture
def reference():
    return SimpleNamespace(
        n_components=1,
        n_features_in_=3,
        covariance_type="full",
        weights_=np.ones(1),
        means_=np.zeros((1, 3)),
        covariances_=np.eye(3)[None],
    )


@pytest.fixture(scope="session")
def gmm():
    rng = np.random.default_rng(73)
    data = np.concatenate([rng.normal(size=(120, 3)), rng.normal(3, 0.5, size=(120, 3))])
    return GaussianMixture(2, covariance_type="full", random_state=31).fit(data)

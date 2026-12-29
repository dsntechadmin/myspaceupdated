from copy import deepcopy

import jax
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.mixture import GaussianMixture

from myspace import MySpace


@pytest.mark.parametrize("terms", [("x",), ("xv",), ("xx",), ("x", "xv", "xx")])
def test_likelihood_matches_independent_sklearn(gmm, terms):
    rng = np.random.default_rng(55)
    x, v = rng.normal(size=(2, 9, 3))
    m = MySpace(gmm, terms)
    p = rng.normal(0, 0.01, m._p_size)
    transformed = np.asarray(m.get_model_v(v, x, tensors=m._unpack_p(p)))
    assert_allclose(m.objective(p, v, x), -gmm.score_samples(transformed).mean(), rtol=1e-12)


@pytest.mark.parametrize("terms", [("x",), ("xv",), ("xx",), ("x", "xv", "xx")])
def test_autodiff_matches_finite_differences(gmm, terms):
    rng = np.random.default_rng(81)
    m = MySpace(gmm, terms)
    x, v = rng.normal(size=(2, 4, 3))
    p = rng.normal(0, 0.01, m._p_size)
    _, actual = m.objective_and_grad(p, v, x)
    expected = np.zeros_like(p)
    for i in range(len(p)):
        step = np.zeros_like(p)
        step[i] = 1e-5
        expected[i] = (
            float(m.objective(p + step, v, x)) - float(m.objective(p - step, v, x))
        ) / 2e-5
    assert_allclose(actual, expected, atol=2e-8, rtol=2e-6)


def test_quadratic_tensor_symmetry_and_backend_agreement(reference):
    m = MySpace(reference, ["xx"])
    p = np.arange(18, dtype=float)
    numpy_tensor = m._unpack_p(p)["Cijl"]
    with jax.enable_x64():
        jax_tensor = m._unpack_p(p, jax=True)["Cijl"]
    assert_array_equal(numpy_tensor, jax_tensor)
    assert_array_equal(numpy_tensor, numpy_tensor.swapaxes(1, 2))
    assert_array_equal(numpy_tensor[1], [[6, 7, 8], [7, 9, 10], [8, 10, 11]])
    x = np.array([[1.0, 2.0, 3.0]])
    expected = np.array(
        [
            [
                sum(numpy_tensor[i, j, k] * x[0, j] * x[0, k] for j in range(3) for k in range(3))
                for i in range(3)
            ]
        ]
    )
    assert_allclose(m.get_model_v(np.zeros((1, 3)), x, {"Cijl": numpy_tensor}), expected)


def test_fit_recovers_known_linear_correction(reference):
    rng = np.random.default_rng(12)
    x = rng.normal(size=(80, 3))
    correction = rng.normal(0, 0.1, size=(3, 3))
    v = x @ correction.T
    m = MySpace(reference)
    result, tensors = m.fit(x, v, gtol=1e-9)
    assert result.success
    assert_allclose(tensors["Aij"], -correction, atol=2e-8)
    assert_allclose(m.get_model_v(v, x), 0, atol=5e-8)


def test_failed_fit_clears_cached_solution(reference):
    rng = np.random.default_rng(40)
    x, v = rng.normal(size=(2, 30, 3))
    m = MySpace(reference)
    m.tensors = {"Aij": np.eye(3)}
    with pytest.warns(RuntimeWarning, match="did not converge"):
        result, tensors = m.fit(x, v, maxiter=1)
    assert not result.success
    assert tensors is None and m.tensors is None
    with pytest.raises(ValueError, match="no fitted tensors"):
        m.get_model_v(v, x)


@pytest.mark.parametrize("bad", [[], "x", ["bad"], ["x", "x"], [None], {"x"}])
def test_invalid_terms_rejected(reference, bad):
    with pytest.raises(ValueError, match="terms"):
        MySpace(reference, bad)


def test_term_list_and_gmm_are_copied(reference):
    terms = ["xx", "x"]
    m = MySpace(reference, terms)
    terms.clear()
    reference.means_[0, 0] = 42
    assert m.terms == ("x", "xx")
    assert m.mu_ki[0, 0] == 0


@pytest.mark.parametrize(
    "attr,value",
    [
        ("weights_", [-1.0]),
        ("weights_", [2.0]),
        ("weights_", [np.nan]),
        ("means_", [[0, 0]]),
        ("covariances_", np.zeros((1, 3, 3))),
        ("covariances_", [[[1, 1, 0], [0, 1, 0], [0, 0, 1]]]),
        ("covariances_", [np.eye(2)]),
        ("n_features_in_", 2),
        ("covariance_type", "diag"),
        ("n_components", 0),
    ],
)
def test_invalid_gmm_rejected(reference, attr, value):
    setattr(reference, attr, value)
    with pytest.raises(ValueError):
        MySpace(reference)


def test_unfitted_gmm_rejected():
    with pytest.raises(ValueError, match="fitted"):
        MySpace(GaussianMixture())


def test_zero_weight_component_is_ignored(reference):
    g = deepcopy(reference)
    g.n_components = 2
    g.weights_ = np.array([1.0, 0.0])
    g.means_ = np.array([[0.0, 0.0, 0.0], [100.0, 100.0, 100.0]])
    g.covariances_ = np.repeat(np.eye(3)[None], 2, axis=0)
    m = MySpace(g)
    assert_allclose(
        m.objective(np.zeros(9), np.zeros((2, 3)), np.zeros((2, 3))), 1.5 * np.log(2 * np.pi)
    )


@pytest.mark.parametrize(
    "x,v",
    [
        (np.zeros((0, 3)), np.zeros((0, 3))),
        (np.zeros((2, 3)), np.zeros((3, 3))),
        (np.zeros((2, 2)), np.zeros((2, 2))),
        (np.zeros(3), np.zeros(3)),
        (np.full((2, 3), np.nan), np.zeros((2, 3))),
        (np.zeros((2, 3)), np.full((2, 3), np.inf)),
        (np.full((2, 3), "1"), np.zeros((2, 3))),
        (np.zeros((2, 3), dtype=complex), np.zeros((2, 3))),
    ],
)
def test_bad_training_data_rejected(reference, x, v):
    m = MySpace(reference)
    m.tensors = {"Aij": np.eye(3)}
    with pytest.raises(ValueError):
        m.fit(x, v)
    assert m.tensors is None


@pytest.mark.parametrize("p", [np.zeros(8), np.zeros((3, 3)), np.full(9, np.inf)])
def test_bad_parameters(reference, p):
    with pytest.raises(ValueError, match="parameters"):
        MySpace(reference).fit(np.ones((2, 3)), np.ones((2, 3)), p0=p)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"maxiter": 0},
        {"maxiter": True},
        {"maxiter": 1.5},
        {"gtol": 0},
        {"gtol": np.nan},
        {"gtol": "small"},
    ],
)
def test_invalid_optimizer_options(reference, kwargs):
    with pytest.raises(ValueError):
        MySpace(reference).fit(np.ones((2, 3)), np.ones((2, 3)), **kwargs)


@pytest.mark.parametrize(
    "tensors",
    [
        {},
        [],
        {"unknown": np.eye(3)},
        {"B": np.zeros((8, 3))},
        {"Aij": np.ones(3)},
        {"Aij": np.full((3, 3), np.nan)},
    ],
)
def test_invalid_tensors(reference, tensors):
    with pytest.raises(ValueError):
        MySpace(reference).get_model_v(np.ones((2, 3)), np.ones((2, 3)), tensors)


def test_empty_transform_and_overflow(reference):
    m = MySpace(reference)
    assert m.get_model_v(np.zeros((0, 3)), np.zeros((0, 3)), {"Aij": np.eye(3)}).shape == (0, 3)
    with pytest.raises(FloatingPointError):
        m.get_model_v(np.zeros((1, 3)), np.full((1, 3), 1e308), {"Aij": np.full((3, 3), 1e308)})
    with pytest.raises(FloatingPointError):
        m.objective(np.ones(9), np.full((1, 3), 1e308), np.ones((1, 3)))
    with pytest.raises(FloatingPointError):
        m.objective_and_grad(np.ones(9), np.full((1, 3), 1e308), np.ones((1, 3)))
    with pytest.raises(FloatingPointError):
        m.fit(np.ones((1, 3)), np.full((1, 3), 1e308))


def test_no_global_precision_change_and_b_basis(reference):
    before = jax.config.x64_enabled
    m = MySpace(reference, ["xv"])
    with pytest.raises(ValueError, match="B tensor"):
        m._get_B()
    m.tensors = {"B": np.ones((8, 3))}
    assert_allclose(np.trace(m._get_B(), axis1=1, axis2=2), 0)
    m.get_model_v([[1.0, 2.0, 3.0]], [[3.0, 2.0, 1.0]])
    assert jax.config.x64_enabled == before

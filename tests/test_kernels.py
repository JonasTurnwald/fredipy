import pytest
import numpy as np
from typing import List, Callable
from numpy.testing import assert_allclose

from fredipy import kernels
from fredipy.util import make_column_vector

rng = np.random.RandomState(1)


def rbf_reference(
        x: float,
        y: float,
        variance: float,
        lengthscale: float
        ) -> float:
    sqdist = (x / lengthscale - y / lengthscale) @ (x / lengthscale - y / lengthscale)
    return variance**2 * np.exp(-0.5 * sqdist)


@pytest.mark.parametrize("n_test, n_dim", [
    [10, 1],
    [10, 2],
    [10, 3]
    ])
def test_sqdist(
        n_test: int,
        n_dim: int
        ) -> None:

    kernel = kernels.Kernel()

    X = rng.randn(n_test, n_dim)
    Y = rng.randn(n_test, n_dim)

    results = kernel._sqdist(X, Y)

    for i in range(n_test):
        for j in range(n_test):
            ref_result = (X[i] - Y[j]) @ (X[i] - Y[j])
            assert_allclose(results[i, j], ref_result)


@pytest.mark.parametrize("variance, lengthscale, n_test", [[2, 0.5, 10]])
def test_rbf_1d(
        variance: float,
        lengthscale: float,
        n_test: int
        ) -> None:
    for kernel in [kernels.RadialBasisFunction(variance=variance, lengthscale=lengthscale),
                   kernels.RBF(variance=variance, lengthscale=lengthscale)]:

        X = rng.randn(n_test, 1)
        Y = rng.randn(n_test, 1)

        results = kernel(X, Y)
        ref_results = np.zeros_like(results)
        for i in range(n_test):
            for j in range(n_test):
                ref_results[i, j] = rbf_reference(X[i], Y[j], variance, lengthscale)

        assert_allclose(results, ref_results)


@pytest.mark.parametrize("variance, lengthscale, n_test", [[2, [0.5, 0.5], 10]])
def test_rbf_2d(
        variance: float,
        lengthscale: List[float],
        n_test: int
        ) -> None:

    kernel = kernels.RadialBasisFunction(variance=variance, lengthscale=lengthscale)

    X = rng.randn(n_test, 2)
    Y = rng.randn(n_test, 2)
    print(Y.shape)
    results = kernel(X, Y)
    ref_results = np.zeros_like(results)
    print(results.shape)
    for i in range(n_test):
        for j in range(n_test):
            ref_results[i, j] = rbf_reference(X[i], Y[j], variance, lengthscale)

    assert_allclose(results, ref_results)


@pytest.mark.parametrize("variance, lengthscale, params", [
    [2, 1, [2, 1]],
    [2, 1, [2, [1]]],
    [2, [1, 1], [2, 1, 1]],
    [2, [1, 1, 1], [2, 1, 1, 1]]
    ])
def test_rbf_set_params(
        variance: float,
        lengthscale: float | list[float],
        params: List[float]
        ) -> None:
    kernel = kernels.RadialBasisFunction(variance=variance, lengthscale=lengthscale)
    kernel.set_params(params)

    assert kernel.variance == params[0]
    assert kernel.lengthscale == params[1:]


@pytest.mark.parametrize("variance, lengthscale, asymp", [
    [2, 1, lambda x: 1 / x**2],
    [2, 1, lambda x: x**2],
    [2, 1, lambda x: np.ones_like(x)]
    ])
def test_uv_asymptotics(
        variance: float,
        lengthscale: float,
        asymp: Callable[[np.ndarray], np.ndarray]
        ) -> None:
    """Checks if the kernel actually agrees with the square of the enforced uv asymptotics far in the UV"""

    rbf = kernels.RadialBasisFunction(variance=variance, lengthscale=lengthscale)

    kernel = kernels.AsymptoticKernel(kernel=rbf)
    kernel.add_asymptotics(region="uv", asymptotics=asymp)
    kernel.set_params([2 + 0.5 * rng.randn(), 2 + 0.5 * rng.randn()])

    x1 = make_column_vector(np.array([50. + rng.randn()]))
    x2 = make_column_vector(np.array([60. + rng.randn()]))
    result = kernel(x1).item() / kernel(x2).item()
    ref_result = asymp(x1).item() / asymp(x2).item()

    assert abs(np.sqrt(result) - ref_result) < 1e-4


@pytest.mark.parametrize("variance, lengthscale, n_test", [[2, 0.5, 10]])
def test_matern12_1d(
        variance: float,
        lengthscale: float,
        n_test: int
        ) -> None:
    kernel = kernels.Matern12(variance=variance, lengthscale=lengthscale)

    X = rng.randn(n_test, 1)
    Y = rng.randn(n_test, 1)

    results = kernel.make(X, Y)
    ref_results = variance**2 * np.exp(-np.sqrt(kernel._sqdist(X / lengthscale, Y / lengthscale)))

    assert_allclose(results, ref_results)


@pytest.mark.parametrize("variance, lengthscale, n_test", [[2, [0.5, 0.5], 10]])
def test_matern12_2d(
        variance: float,
        lengthscale: List[float],
        n_test: int
        ) -> None:
    kernel = kernels.Matern12(variance=variance, lengthscale=lengthscale)

    X = rng.randn(n_test, 2)
    Y = rng.randn(n_test, 2)

    results = kernel.make(X, Y)
    ref_results = variance**2 * np.exp(-np.sqrt(kernel._sqdist(X / lengthscale, Y / lengthscale)))

    assert_allclose(results, ref_results)


@pytest.mark.parametrize("variance, lengthscale, params", [
    [2, 1, [2, 1]],
    [2, 1, [2, [1]]],
    [2, [1, 1], [2, 1, 1]],
    [2, [1, 1, 1], [2, 1, 1, 1]]
    ])
def test_matern12_set_params(
        variance: float,
        lengthscale: float | list[float],
        params: List[float]
        ) -> None:
    kernel = kernels.Matern12(variance=variance, lengthscale=lengthscale)
    kernel.set_params(params)

    assert kernel.variance == params[0]
    assert kernel.lengthscale == params[1:]


# Repeat the same tests for Matern32
@pytest.mark.parametrize("variance, lengthscale, n_test", [[2, 0.5, 10]])
def test_matern32_1d(
        variance: float,
        lengthscale: float,
        n_test: int
        ) -> None:
    kernel = kernels.Matern32(variance=variance, lengthscale=lengthscale)

    X = rng.randn(n_test, 1)
    Y = rng.randn(n_test, 1)

    results = kernel.make(X, Y)
    dist = np.sqrt(3 * kernel._sqdist(X / lengthscale, Y / lengthscale))
    ref_results = variance**2 * (1 + dist) * np.exp(-dist)

    assert_allclose(results, ref_results)


@pytest.mark.parametrize("variance, lengthscale, n_test", [[2, [0.5, 0.5], 10]])
def test_matern32_2d(
        variance: float,
        lengthscale: List[float],
        n_test: int
        ) -> None:
    kernel = kernels.Matern32(variance=variance, lengthscale=lengthscale)

    X = rng.randn(n_test, 2)
    Y = rng.randn(n_test, 2)

    results = kernel.make(X, Y)
    dist = np.sqrt(3 * kernel._sqdist(X / lengthscale, Y / lengthscale))
    ref_results = variance**2 * (1 + dist) * np.exp(-dist)

    assert_allclose(results, ref_results)


@pytest.mark.parametrize("variance, lengthscale, params", [
    [2, 1, [2, 1]],
    [2, 1, [2, [1]]],
    [2, [1, 1], [2, 1, 1]],
    [2, [1, 1, 1], [2, 1, 1, 1]]
    ])
def test_matern32_set_params(
        variance: float,
        lengthscale: float | list[float],
        params: List[float]
        ) -> None:
    kernel = kernels.Matern32(variance=variance, lengthscale=lengthscale)
    kernel.set_params(params)

    assert kernel.variance == params[0]
    assert kernel.lengthscale == params[1:]


# Repeat the same tests for Matern52
@pytest.mark.parametrize("variance, lengthscale, n_test", [[2, 0.5, 10]])
def test_matern52_1d(
        variance: float,
        lengthscale: float,
        n_test: int
        ) -> None:
    kernel = kernels.Matern52(variance=variance, lengthscale=lengthscale)

    X = rng.randn(n_test, 1)
    Y = rng.randn(n_test, 1)

    results = kernel.make(X, Y)
    dist = np.sqrt(5 * kernel._sqdist(X / lengthscale, Y / lengthscale))
    ref_results = variance**2 * (1 + dist + dist**2 / 3) * np.exp(-dist)

    assert_allclose(results, ref_results)


@pytest.mark.parametrize("variance, lengthscale, n_test", [[2, [0.5, 0.5], 10]])
def test_matern52_2d(
        variance: float,
        lengthscale: List[float],
        n_test: int
        ) -> None:
    kernel = kernels.Matern52(variance=variance, lengthscale=lengthscale)

    X = rng.randn(n_test, 2)
    Y = rng.randn(n_test, 2)

    results = kernel.make(X, Y)
    dist = np.sqrt(5 * kernel._sqdist(X / lengthscale, Y / lengthscale))
    ref_results = variance**2 * (1 + dist + dist**2 / 3) * np.exp(-dist)

    assert_allclose(results, ref_results)


@pytest.mark.parametrize("variance, lengthscale, params", [
    [2, 1, [2, 1]],
    [2, 1, [2, [1]]],
    [2, [1, 1], [2, 1, 1]],
    [2, [1, 1, 1], [2, 1, 1, 1]]
    ])
def test_matern52_set_params(
        variance: float,
        lengthscale: float | list[float],
        params: List[float]
        ) -> None:
    kernel = kernels.Matern52(variance=variance, lengthscale=lengthscale)
    kernel.set_params(params)

    assert kernel.variance == params[0]
    assert kernel.lengthscale == params[1:]


@pytest.mark.parametrize("variance, lengthscale", [
    [2.0, 1.5],            # 1D
    [2.0, [0.5, 1.5]],     # 2D -- catches late-binding closure bugs
    ])
def test_rbf_params_gradient(
        variance: float,
        lengthscale: float | list[float],
        ) -> None:
    """Check analytical gradient against finite differences for each hyperparameter."""
    kernel = kernels.RadialBasisFunction(variance=variance, lengthscale=lengthscale)
    n_dim = len(kernel.lengthscale)
    n_test = 5
    X = rng.randn(n_test, n_dim)
    Y = rng.randn(n_test, n_dim)

    params = [kernel.variance] + list(kernel.lengthscale)

    # collect analytical gradients before mutating kernel state
    grad = kernel.params_gradient()
    analytical = [grad[idx](X, Y) for idx in range(kernel.dim)]

    eps = 1e-5
    for idx in range(kernel.dim):
        # central finite difference
        params_plus = list(params)
        params_plus[idx] += eps
        params_minus = list(params)
        params_minus[idx] -= eps

        kernel.set_params(params_plus)
        kernel._empty_cache()
        K_plus = kernel.make(X, Y, cache=False)
        kernel.set_params(params_minus)
        kernel._empty_cache()
        K_minus = kernel.make(X, Y, cache=False)

        numerical = (K_plus - K_minus) / (2 * eps)
        assert_allclose(analytical[idx], numerical, rtol=1e-4)

    # restore
    kernel.set_params(params)


@pytest.mark.parametrize("variance, lengthscale", [
    [2.0, 1.5],            # 1D
    [2.0, [0.5, 1.5]],     # 2D -- catches late-binding closure bugs
    ])
def test_matern32_params_gradient(
        variance: float,
        lengthscale: float | list[float],
        ) -> None:
    """Check analytical gradient against finite differences for each hyperparameter.

    Cloned from test_rbf_params_gradient's structure (plan docs/matern_kernel_plan.md section 5).
    """
    kernel = kernels.Matern32(variance=variance, lengthscale=lengthscale)
    n_dim = len(kernel.lengthscale)
    n_test = 5
    X = rng.randn(n_test, n_dim)
    Y = rng.randn(n_test, n_dim)

    params = [kernel.variance] + list(kernel.lengthscale)

    # collect analytical gradients before mutating kernel state
    grad = kernel.params_gradient()
    analytical = [grad[idx](X, Y) for idx in range(kernel.dim)]

    eps = 1e-5  # Central finite-difference step for the hyperparameter gradient check (plan section 5).
    for idx in range(kernel.dim):
        # central finite difference
        params_plus = list(params)
        params_plus[idx] += eps
        params_minus = list(params)
        params_minus[idx] -= eps

        kernel.set_params(params_plus)
        kernel._empty_cache()
        K_plus = kernel.make(X, Y, cache=False)
        kernel.set_params(params_minus)
        kernel._empty_cache()
        K_minus = kernel.make(X, Y, cache=False)

        numerical = (K_plus - K_minus) / (2 * eps)
        # rtol per plan section 5's Phase 1 bullet.
        assert_allclose(analytical[idx], numerical, rtol=1e-4)

    # restore
    kernel.set_params(params)


@pytest.mark.parametrize("variance, lengthscale", [
    [2.0, 1.5],            # 1D
    [2.0, [0.5, 1.5]],     # 2D -- catches late-binding closure bugs
    ])
def test_matern52_params_gradient(
        variance: float,
        lengthscale: float | list[float],
        ) -> None:
    """Check analytical gradient against finite differences for each hyperparameter.

    Cloned from test_rbf_params_gradient's structure (plan docs/matern_kernel_plan.md section 5).
    """
    kernel = kernels.Matern52(variance=variance, lengthscale=lengthscale)
    n_dim = len(kernel.lengthscale)
    n_test = 5
    X = rng.randn(n_test, n_dim)
    Y = rng.randn(n_test, n_dim)

    params = [kernel.variance] + list(kernel.lengthscale)

    # collect analytical gradients before mutating kernel state
    grad = kernel.params_gradient()
    analytical = [grad[idx](X, Y) for idx in range(kernel.dim)]

    eps = 1e-5  # Central finite-difference step for the hyperparameter gradient check (plan section 5).
    for idx in range(kernel.dim):
        # central finite difference
        params_plus = list(params)
        params_plus[idx] += eps
        params_minus = list(params)
        params_minus[idx] -= eps

        kernel.set_params(params_plus)
        kernel._empty_cache()
        K_plus = kernel.make(X, Y, cache=False)
        kernel.set_params(params_minus)
        kernel._empty_cache()
        K_minus = kernel.make(X, Y, cache=False)

        numerical = (K_plus - K_minus) / (2 * eps)
        # rtol per plan section 5's Phase 1 bullet.
        assert_allclose(analytical[idx], numerical, rtol=1e-4)

    # restore
    kernel.set_params(params)


def _check_matern_derivatives(
        kernel_cls,
        variance: float,
        lengthscale: float,
        ) -> None:
    """Shared body for test_matern{32,52}_derivatives below (not collected by pytest itself,
    since its name does not start with 'test_'; called directly by each named test).

    Checks dK_dx/dK_dy against finite differences of make(), and d2K_dxdy against a
    second-order finite difference, per plan docs/matern_kernel_plan.md section 5.

    dK_dx/dK_dy/d2K_dxdy are only defined in the 1-D convention (matching
    RadialBasisFunction's own dK_dx/dK_dy, which likewise use lengthscale[0] and broadcast;
    see plan section 4), so this check is 1-D only.
    """
    kernel = kernel_cls(variance=variance, lengthscale=lengthscale)
    n_test = 6
    X = rng.randn(n_test, 1)
    Y = rng.randn(n_test, 1)

    eps = 1e-4  # Finite-difference step; 1e-6 gives ~1e-3 noise on the 2nd derivative (plan section 5).

    analytical_dK_dx = kernel.dK_dx(X, Y)
    analytical_dK_dy = kernel.dK_dy(X, Y)
    analytical_d2K_dxdy = kernel.d2K_dxdy(X, Y)

    # dK_dx: central finite difference of make() in the first argument.
    K_x_plus = kernel.make(X + eps, Y, cache=False)
    K_x_minus = kernel.make(X - eps, Y, cache=False)
    numerical_dK_dx = (K_x_plus - K_x_minus) / (2 * eps)
    assert_allclose(analytical_dK_dx, numerical_dK_dx, rtol=1e-4, atol=1e-6)

    # dK_dy: central finite difference of make() in the second argument.
    K_y_plus = kernel.make(X, Y + eps, cache=False)
    K_y_minus = kernel.make(X, Y - eps, cache=False)
    numerical_dK_dy = (K_y_plus - K_y_minus) / (2 * eps)
    assert_allclose(analytical_dK_dy, numerical_dK_dy, rtol=1e-4, atol=1e-6)

    # d2K_dxdy: second-order (mixed) finite difference of make() in both arguments.
    K_pp = kernel.make(X + eps, Y + eps, cache=False)
    K_pm = kernel.make(X + eps, Y - eps, cache=False)
    K_mp = kernel.make(X - eps, Y + eps, cache=False)
    K_mm = kernel.make(X - eps, Y - eps, cache=False)
    numerical_d2K_dxdy = (K_pp - K_pm - K_mp + K_mm) / (4 * eps**2)
    assert_allclose(analytical_d2K_dxdy, numerical_d2K_dxdy, rtol=1e-3, atol=1e-3)


def test_matern32_derivatives() -> None:
    """dK_dx/dK_dy/d2K_dxdy vs. finite differences for Matern-3/2 (plan section 5)."""
    _check_matern_derivatives(kernels.Matern32, 2.0, 1.5)


def test_matern52_derivatives() -> None:
    """dK_dx/dK_dy/d2K_dxdy vs. finite differences for Matern-5/2 (plan section 5)."""
    _check_matern_derivatives(kernels.Matern52, 2.0, 1.5)

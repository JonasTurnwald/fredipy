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


# ---------------------------------------------------------------------------------------------
# Selectable Hill blend (docs/rewrite_plan.md section 4, "Taken 2026-09-22 (gluon coworking:
# data_cov scan, selectable Hill blend)"). "logistic" is the kernel's original, always-linear-in-x
# blend; "hill" switches only the two *rising* transition weights to a logistic in ln(x)
# (hill_softtheta), leaving the two *falling* weights (and hence every large-w cutoff) unchanged.
# ---------------------------------------------------------------------------------------------

def _make_asymp_kernel(
        blend: str,
        uv: bool = True,
        ir: bool = True,
        mu_uv: float = 3.0,
        l_uv: float = 0.3,
        mu_ir: float = 0.5,
        l_ir: float = 0.1,
        variance: float = 1.3,
        lengthscale: float = 1.1,
        ) -> "kernels.AsymptoticKernel":
    """AsymptoticKernel with a plain RBF base and the requested blend/branches, for the gradient
    and validation tests below. UV shape (exp(-w), bounded everywhere including w=0) and IR shape
    (w**2, the repo's actual propagator-type IR form) are deliberately simple synthetic stand-ins,
    not physics kernels -- this file tests the generic AsymptoticKernel machinery only."""
    base = kernels.RadialBasisFunction(variance=variance, lengthscale=lengthscale)
    kernel = kernels.AsymptoticKernel(kernel=base, blend=blend)
    if uv:
        kernel.add_asymptotics(region="UV", asymptotics=lambda w: np.exp(-w))
    if ir:
        kernel.add_asymptotics(region="IR", asymptotics=lambda w: w**2)
    if uv and ir:
        asymp_params = [mu_uv, l_uv, mu_ir, l_ir]
    elif ir:
        asymp_params = [mu_ir, l_ir]
    else:
        asymp_params = [mu_uv, l_uv]
    kernel.set_params(asymp_params=asymp_params, kernel_params=[variance, lengthscale])
    return kernel


def test_asymptotic_kernel_blend_defaults_to_logistic() -> None:
    rbf = kernels.RadialBasisFunction(variance=1.0, lengthscale=1.0)
    kernel = kernels.AsymptoticKernel(kernel=rbf)
    assert kernel.blend == "logistic"
    assert kernel.blend in kernels.BLEND_SHAPES


@pytest.mark.parametrize("blend", kernels.BLEND_SHAPES)
def test_asymptotic_kernel_blend_selectable(blend) -> None:
    rbf = kernels.RadialBasisFunction(variance=1.0, lengthscale=1.0)
    kernel = kernels.AsymptoticKernel(kernel=rbf, blend=blend)
    assert kernel.blend == blend


def test_asymptotic_kernel_invalid_blend_raises() -> None:
    rbf = kernels.RadialBasisFunction(variance=1.0, lengthscale=1.0)
    with pytest.raises(ValueError):
        kernels.AsymptoticKernel(kernel=rbf, blend="not-a-blend")


@pytest.mark.parametrize("blend, uv, ir", [
    ("logistic", True, True),
    ("logistic", True, False),
    ("logistic", False, True),
    ("hill", True, True),
    ("hill", True, False),
    ("hill", False, True),
    ])
def test_asymptotic_kernel_params_gradient_matches_finite_differences(blend, uv, ir) -> None:
    """AsymptoticKernel.params_gradient vs. central finite differences, for both blends and every
    branch combination, at nodes spanning w = 0 (the deep-IR limit the hill x=0 guard exists for)
    to far UV (docs/rewrite_plan.md section 4 "selectable Hill blend"; gates the per-factor
    hill/logistic derivative split documented in params_gradient's own docstring)."""
    kernel = _make_asymp_kernel(blend, uv=uv, ir=ir)

    # Nodes deliberately include x = 0 and a far-UV node, plus mid-range points straddling both
    # transition windows (mu_uv=3.0/l_uv=0.3, mu_ir=0.5/l_ir=0.1 from _make_asymp_kernel).
    X = make_column_vector(np.array([0.0, 0.01, 0.2, 0.5, 1.0, 3.0, 10.0]))
    Y = make_column_vector(np.array([0.0, 0.05, 0.3, 0.8, 2.0, 5.0, 20.0]))

    if uv and ir:
        params = [1.3, 1.1, 3.0, 0.3, 0.5, 0.1]
        names = ["variance", "lengthscale", "mu_uv", "l_uv", "mu_ir", "l_ir"]
    elif ir:
        params = [1.3, 1.1, 0.5, 0.1]
        names = ["variance", "lengthscale", "mu_ir", "l_ir"]
    else:
        params = [1.3, 1.1, 3.0, 0.3]
        names = ["variance", "lengthscale", "mu_uv", "l_uv"]

    def _set(p):
        kernel.set_params(asymp_params=p[2:], kernel_params=p[:2])

    _set(params)
    grads = kernel.params_gradient()
    analytical = [g(X, Y) for g in grads]
    for a in analytical:
        assert np.all(np.isfinite(a))

    eps = 1e-6
    for idx, name in enumerate(names):
        p_plus = list(params)
        p_plus[idx] += eps
        p_minus = list(params)
        p_minus[idx] -= eps

        _set(p_plus)
        kernel._empty_cache()
        K_plus = kernel.make(X, Y, cache=False)

        _set(p_minus)
        kernel._empty_cache()
        K_minus = kernel.make(X, Y, cache=False)

        numerical = (K_plus - K_minus) / (2 * eps)
        assert_allclose(
            analytical[idx], numerical, rtol=1e-4, atol=1e-8,
            err_msg=f"blend={blend} uv={uv} ir={ir} param={name}",
        )

    _set(params)


def test_asymptotic_kernel_hill_mode_base_kernel_term_vanishes_at_zero() -> None:
    """Regression guard for the deep-IR plateau bug (docs/rewrite_plan.md section 4, "Deep-IR
    plateau root cause": the base kernel has a floor on the IR side too, sigma_+^IR(0), the
    ``_ir_leak_note`` rule). Isolates the base-kernel (B) term by turning the UV branch off
    (self.uv=0 makes its softtheta(sign=0)=1 windowing a no-op) and using an IR shape (constant 1)
    that does not itself vanish at w=0, so the IR-asymptotics (A) term does not mask B's own
    behaviour there. Under blend="hill" the base-kernel weight (rising, hill-eligible) is exactly
    zero at w=0, so K(0,0) is exactly the A term alone; under blend="logistic" it floors at the
    nonzero constant predicted by fredipy.util.softtheta directly."""
    from fredipy.util import softtheta

    mu_ir, l_ir, variance, lengthscale = 0.3, 0.15, 1.3, 1.1  # mu_ir/l_ir=2: a sizeable, non-tiny floor

    def build(blend):
        base = kernels.RadialBasisFunction(variance=variance, lengthscale=lengthscale)
        kernel = kernels.AsymptoticKernel(kernel=base, blend=blend)
        kernel.add_asymptotics(region="IR", asymptotics=lambda w: np.ones_like(w))
        kernel.set_params(asymp_params=[mu_ir, l_ir], kernel_params=[variance, lengthscale])
        return kernel

    x0 = make_column_vector(np.array([0.0]))
    K_hill = build("hill").make(x0, x0, cache=False).item()
    K_logistic = build("logistic").make(x0, x0, cache=False).item()

    F_ir_0 = softtheta(np.array([0.0]), mu_ir, l_ir, -1).item()  # A term's own weight at w=0 (logistic)
    A_0 = F_ir_0 ** 2  # ir_asymptotics(0)**2 == 1
    # Under hill the falling IR-branch weight is softtheta with the slope-matched width l*mu.
    A_0_hill = softtheta(np.array([0.0]), mu_ir, l_ir * mu_ir, -1).item() ** 2
    R_ir_logistic_0 = softtheta(np.array([0.0]), mu_ir, l_ir, 1).item()
    B_logistic_0 = R_ir_logistic_0 ** 2 * variance ** 2  # base kernel value at (0,0) is variance**2

    assert K_hill == pytest.approx(A_0_hill, abs=1e-12)                # B term exactly zero under hill
    assert K_logistic == pytest.approx(A_0 + B_logistic_0, rel=1e-10)  # B term the nonzero floor

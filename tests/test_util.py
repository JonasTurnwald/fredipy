import numpy as np
import pytest

from fredipy.util import softtheta, hill_softtheta, make_column_vector, make_row_vector, allclose


def test_softtheta():
    x = np.array([-1e2, 0, 1e2])
    mu0 = 0
    l0 = 1

    sign = 1
    result = softtheta(x, mu0, l0, sign)
    expected = np.array([0, 0.5, 1])

    assert np.allclose(result, expected)

    sign = -1
    result = softtheta(x, mu0, l0, sign)
    expected = np.array([1, 0.5, 0])

    assert np.allclose(result, expected)

    sign = 0
    result = softtheta(x, mu0, l0, sign)
    expected = np.ones_like(x)

    assert np.allclose(result, expected)


def test_softtheta_sign_negative_does_not_overflow_to_nan():
    # Regression test: x deep below mu0 relative to l0 (e.g. deep-IR kernel evaluations with a
    # narrow l_ir) previously overflowed exp() in the sign<0 branch's direct exp/(exp+1) form,
    # producing inf/inf = nan instead of the correct limit of 1.0.
    x = np.array([0.0, 1e-3])
    mu0, l0 = 1.0, 1e-3  # (mu0 - x)/l0 >> 709 for both x values: exp() overflows

    result = softtheta(x, mu0, l0, -1)

    assert np.all(np.isfinite(result))
    assert np.allclose(result, 1.0)


def test_hill_softtheta_closed_form():
    # Closed form for sign > 0: 1/(1+(mu0/x)^(1/l0)) == x^n/(x^n+mu0^n) with n = 1/l0.
    x = np.array([0.5, 1.0, 2.0, 10.0])
    mu0, l0 = 2.0, 0.5  # n = 1/l0 = 2
    n = 1.0 / l0

    result = hill_softtheta(x, mu0, l0, 1)
    expected = x**n / (x**n + mu0**n)
    assert np.allclose(result, expected)

    # sign < 0 is the exact algebraic complement.
    result_neg = hill_softtheta(x, mu0, l0, -1)
    assert np.allclose(result_neg, 1.0 - expected)

    # sign == 0: no cutoff, matches softtheta's own sign==0 convention.
    result_zero = hill_softtheta(x, mu0, l0, 0)
    assert np.allclose(result_zero, np.ones_like(x))


def test_hill_softtheta_zero_is_exact_without_warnings():
    # x = 0 is the deep-IR/deep-UV limit this function exists for: sign > 0 must vanish exactly,
    # sign < 0 must saturate to exactly 1, and neither may emit a RuntimeWarning (log(0), 0*inf).
    x = np.array([0.0, 1.0, 5.0])
    mu0, l0 = 1.0, 0.2

    with np.errstate(all="raise"):
        pos = hill_softtheta(x, mu0, l0, 1)
        neg = hill_softtheta(x, mu0, l0, -1)

    assert pos[0] == 0.0
    assert neg[0] == 1.0
    assert np.all(np.isfinite(pos))
    assert np.all(np.isfinite(neg))


def test_hill_softtheta_extremes_finite():
    # A very narrow transition (small l0) and points far on either side of mu0 must stay finite --
    # the overflow-safe e = exp(-|t|) construction is exactly what this guards.
    x = np.array([1e-12, 1e-6, 1e6, 1e12])
    mu0, l0 = 1.0, 1e-3

    for sign in (1, -1):
        result = hill_softtheta(x, mu0, l0, sign)
        assert np.all(np.isfinite(result))
        assert np.all(result >= 0.0) and np.all(result <= 1.0)


def test_hill_softtheta_negative_x_raises():
    with pytest.raises(ValueError):
        hill_softtheta(np.array([-1.0, 1.0]), 1.0, 0.5, 1)


def test_hill_softtheta_nonpositive_mu0_or_l0_raises():
    x = np.array([1.0])
    with pytest.raises(ValueError):
        hill_softtheta(x, 0.0, 0.5, 1)
    with pytest.raises(ValueError):
        hill_softtheta(x, -1.0, 0.5, 1)
    with pytest.raises(ValueError):
        hill_softtheta(x, 1.0, 0.0, 1)
    with pytest.raises(ValueError):
        hill_softtheta(x, 1.0, -0.5, 1)


def test_softtheta_unchanged_by_hill_addition():
    # Regression guard: adding hill_softtheta must not perturb softtheta's own behaviour.
    x = np.array([-1e2, 0, 1e2])
    assert np.allclose(softtheta(x, 0, 1, 1), np.array([0, 0.5, 1]))
    assert np.allclose(softtheta(x, 0, 1, -1), np.array([1, 0.5, 0]))
    assert np.allclose(softtheta(x, 0, 1, 0), np.ones_like(x))


def test_allclose():
    a = np.array([1, 2, 3])
    b = np.array([1, 2, 3])

    assert allclose(a, b)

    a = np.array([1, 2, 3])
    b = np.array([1, 2, 4])

    assert not allclose(a, b)

    a = np.array([1, 2, 3])
    b = np.array([1, 2, 3, 4])

    assert not allclose(a, b)

    a = np.array([[1, 2], [3, 4]])
    b = np.array([[1, 2], [3, 4]])

    assert allclose(a, b)

    a = np.array([[1, 2], [3, 4]])
    b = np.array([[1, 2], [3, 5]])

    assert not allclose(a, b)

    a = np.array([[1, 2], [3, 4]])
    b = np.array([[1, 2, 3], [4, 5, 6]])

    assert not allclose(a, b)

    a = np.array([1, 2, 3])

    assert not allclose(make_column_vector(a), make_row_vector(a))


def test_make_row_vector():
    x = np.array([[1, 2, 3], [4, 5, 6]])
    result = make_row_vector(x)
    expected = np.array([[1, 2, 3, 4, 5, 6]])
    assert np.allclose(result, expected)

    x = np.array([1, 2, 3])
    result = make_row_vector(x)
    expected = np.array([[1, 2, 3]])
    assert np.allclose(result, expected)

    x = 1.5
    result = make_row_vector(x)
    expected = np.array([[1.5]])
    assert np.allclose(result, expected)

    x = 5
    result = make_row_vector(x)
    expected = np.array([[5]])
    assert np.allclose(result, expected)

    x = [1, 2, 3]
    result = make_row_vector(x)
    expected = np.array([[1, 2, 3]])
    assert np.allclose(result, expected)

    x = None
    result = make_row_vector(x)
    expected = None
    assert result == expected


def test_make_column_vector():
    x = np.array([1, 2, 3])
    result = make_column_vector(x)
    expected = np.array([[1], [2], [3]])
    assert np.allclose(result, expected)

    x = np.array([[1, 2, 3], [4, 5, 6]])
    result = make_column_vector(x)
    expected = np.array([[1, 2, 3], [4, 5, 6]])
    assert np.allclose(result, expected)

    x = 1.5
    result = make_column_vector(x)
    expected = np.array([[1.5]])
    assert np.allclose(result, expected)

    x = 5
    result = make_column_vector(x)
    expected = np.array([[5]])
    assert np.allclose(result, expected)

    x = [1, 2, 3]
    result = make_column_vector(x)
    expected = np.array([[1], [2], [3]])
    assert np.allclose(result, expected)

    x = None
    result = make_column_vector(x)
    expected = None
    assert result == expected

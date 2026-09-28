import numpy as np


def allclose(a: np.ndarray, b: np.ndarray):
    # TODO: is the shape check redundant?
    if not a.shape == b.shape:
        return False
    else:
        return np.allclose(a, b)


def make_column_vector(x):

    if type(x) is np.ndarray:
        if x.ndim == 1:
            return x.reshape(-1, 1)
        else:
            return x
    elif type(x) is float or type(x) is int or type(x) is list:
        return np.array(x).reshape(-1, 1)
    else:
        return x


def make_row_vector(x):

    if type(x) is np.ndarray:
        if x.ndim >= 1:
            return x.reshape(1, -1)
    elif type(x) is float or type(x) is int or type(x) is list:
        return np.array(x).reshape(1, -1)
    else:
        return x


def softtheta(
        x: np.ndarray,
        mu0: float,
        l0: float,
        sign: int
        ) -> np.ndarray:
    """Defines the Softtheta, a smooth step-function, for the implementation of the asymptotics

    Parameters
    ----------
    x   : array of position-values.
    mu0 : position of the 'cutoff'.
    l0  : strength of the 'cutoff', if small, steep cutoff, if large, smooth cutoff.
    sign: if positive, from 0 to 1, if negative the other way around. If-else for numerical stability.
    If sign == 0, then there is no cutoff returns ones.
    """
    if sign > 0:
        return 1/(np.exp(-1*(x - mu0)/l0) + 1)

    elif sign < 0:
        # Written as the exact algebraic complement of the sign>0 branch above, rather than as
        # exp(...)/(exp(...)+1) directly: for x far below mu0 (deep cutoff region), the direct
        # form divides inf by inf and returns nan, even though the correct limit is exactly 1.
        # The complement form only ever evaluates the already-overflow-safe sign>0 branch.
        return 1 - 1/(np.exp(-1*(x - mu0)/l0) + 1)

    else:
        return np.ones_like(x)


def hill_softtheta(
        x: np.ndarray,
        mu0: float,
        l0: float,
        sign: int
        ) -> np.ndarray:
    """Hill-type smooth step function: a logistic in ``t = (ln(x) - ln(mu0)) / l0`` rather than in
    ``x`` itself (``softtheta`` above is the linear-``x`` logistic). Selected per kernel by
    ``AsymptoticKernel(kernel, blend="hill")`` (docs/rewrite_plan.md section 4, "Taken 2026-09-22
    (gluon coworking ... selectable Hill blend)"): only the *rising* weights switch to this shape,
    so it only ever needs to handle sign > 0 (and sign == 0) in practice, but sign < 0 is
    implemented too, as the exact algebraic complement, mirroring ``softtheta``'s own structure.

    Closed form (sign > 0): ``1 / (1 + (mu0/x)^(1/l0)) == x^n / (x^n + mu0^n)`` with ``n = 1/l0`` --
    vanishes like ``(x/mu0)^n`` as ``x -> 0`` and saturates to 1 as ``x -> infinity``.

    Parameters
    ----------
    x   : array of position values, must be >= 0 (this function is only ever evaluated on the
    omega axis, which is non-negative by construction; a negative value would make ``ln(x)``
    complex rather than raising a clear error).
    mu0 : position of the 'cutoff', in the same (linear) units as x; must be > 0 (``ln(mu0)`` must
    be finite).
    l0  : strength of the 'cutoff' in ln(x)-space, must be > 0 (mirrors softtheta's l0, but here it
    sets a width in ln(x), not in x).
    sign: if positive, from 0 to 1 as x increases; if negative, the other way around (the exact
    complement, matching softtheta's sign<0 convention). If sign == 0, no cutoff, returns ones.
    """
    if mu0 <= 0 or not np.isfinite(mu0):
        raise ValueError(f"hill_softtheta requires mu0 > 0 (finite), got {mu0}")
    if l0 <= 0 or not np.isfinite(l0):
        raise ValueError(f"hill_softtheta requires l0 > 0 (finite), got {l0}")
    if np.any(np.asarray(x) < 0):
        raise ValueError("hill_softtheta requires x >= 0 (the omega axis is non-negative)")

    if sign == 0:
        return np.ones_like(x)

    # sign > 0 branch, computed once and reused (via the complement) for sign < 0 -- same pattern
    # as softtheta's own sign<0-as-complement-of-sign>0 comment above.
    # t = (ln x - ln mu0) / l0 diverges to -inf exactly at x = 0; np.log(0) itself raises a
    # 'divide by zero' RuntimeWarning that is not a real error here (the -inf limit is the
    # mathematically correct input to the sigmoid below), so it is suppressed locally.
    with np.errstate(divide="ignore"):
        t = (np.log(x) - np.log(mu0)) / l0
    # Overflow-safe logistic: e = exp(-|t|) is always in [0, 1] (never overflows), and the two
    # equivalent forms 1/(1+e) (t>=0) / e/(1+e) (t<0) each stay well-conditioned on their own side.
    # At x = 0 (t = -inf): e = exp(-inf) = 0.0 exactly (no warning), giving e/(1+e) = 0 exactly.
    e = np.exp(-np.abs(t))
    pos = np.where(t >= 0, 1.0 / (1.0 + e), e / (1.0 + e))

    if sign > 0:
        return pos
    else:
        return 1.0 - pos

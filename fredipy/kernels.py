from typing import List, Callable
import numpy as np

from .util import allclose, make_column_vector, make_row_vector, softtheta, hill_softtheta


# The complete set of legal AsymptoticKernel ``blend`` values (docs/rewrite_plan.md section 4,
# "Taken 2026-09-22 (gluon coworking: data_cov scan, selectable Hill blend)"). "logistic" is the
# kernel's original, always-linear-in-x softtheta blend, kept bit-identical. "hill" switches only
# the two *rising* transition weights (the base-kernel weight above mu_ir, the UV-branch weight
# above mu_uv) to a logistic in ln(x) (hill_softtheta); the two *falling* weights (the IR-branch
# weight, the base-kernel weight below mu_uv) stay the linear-x softtheta in both modes, so every
# large-x cutoff stays exponential regardless of blend.
BLEND_SHAPES: tuple[str, ...] = ("logistic", "hill")


class Kernel:
    """Basic kernel structure"""
    def __init__(self):
        self._K = None
        self._x, self._y = np.array([None]), np.array([None])
        self.dim = 0

    def _empty_cache(self) -> None:
        self._K = None
        self._x, self._y = np.array([None]), np.array([None])

    def __call__(
            self,
            x: np.ndarray,
            y: np.ndarray | None = None,
            cache: bool = True,
            ) -> np.ndarray:
        if y is None:
            return self.make(x=x, y=x, cache=cache)
        else:
            return self.make(x=x, y=y, cache=cache)

    def make(
            self,
            x: np.ndarray,
            y: np.ndarray,
            cache: bool = True,
            ) -> np.ndarray:
        """Returns the kernel matrix for given input vectors.

        Parameters
        ----------
        x       : first argument of the kernel, numpy array
        y       : second argument of the kernel, numpy array
        cache   : if True the results are cached, optional

        Returns
        -------
        (len(x), len(y)) - shaped kernel matrix
        """
        raise NotImplementedError('Need to define functional form.')

    def _sqdist(
            self,
            x: np.ndarray,
            y: np.ndarray
            ) -> np.ndarray:
        """Squared distance matrix"""
        return np.sum(x**2, 1)[:, None] + np.sum(y**2, 1) - 2 * x @ y.T

    def set_params(
            self,
            params: list,
            ) -> None:
        """Sets new kernel parameters"""
        raise NotImplementedError('Not defined, modify kernel class')

    def params_gradient(self) -> List[Callable]:
        """Gradient of the Kernel in the direction of the Hyperparameters"""
        raise NotImplementedError('The gradient of this kernel is not implemented')

    def dK_dx(
            self,
            x: np.ndarray,
            y: np.ndarray
            ) -> np.ndarray:
        """Kernel derivative w.r.t. the first argument, optional"""
        raise NotImplementedError('The derivative of this kernel is not implemented')

    def dK_dy(
            self,
            x: np.ndarray,
            y: np.ndarray
            ) -> np.ndarray:
        """Kernel derivative w.r.t. the second argument, optional"""
        raise NotImplementedError('The derivative of this kernel is not implemented')

    def d2K_dxdy(
            self,
            x: np.ndarray,
            y: np.ndarray
            ) -> np.ndarray:
        """Kernel derivative w.r.t. both arguments, optional"""
        raise NotImplementedError('The derivative of this kernel is not implemented')


class Trivial(Kernel):
    def __init__(self):
        pass

    def make(
            self,
            x: np.ndarray,
            y: np.ndarray,
            cache=False):
        """
        Return matrix of shape (len(x), len(y)) with entries set to 1 where
        x == y and 0 otherwise. Identity matrix if vectors x and y are equal.
        """
        return (make_column_vector(x) == make_row_vector(y)).astype(float)


class RadialBasisFunction(Kernel):
    """
    Standard Radial Basis Function (RBF) kernel, sometimes called Gaussian kernel
    or Exponential Quadratic kernel or Squared Exponential kernel.

    Parameters
    ----------
    variance    : variance, scalar
    lengthscale : length scale, scalar or vector

    Output: variance^2 exp(-0.5 (x - y)^2 / lengthscale^2)
    """
    def __init__(
            self,
            variance: float,
            lengthscale: float | list[float]
            ) -> None:
        super().__init__()
        self.variance = variance
        if type(lengthscale) is float or type(lengthscale) is int:
            self.dim = 2
            self.lengthscale = [1.*lengthscale]
        elif type(lengthscale) is list:
            self.dim = len(lengthscale) + 1
            self.lengthscale = lengthscale

    def make(
            self,
            x: np.ndarray,
            y: np.ndarray,
            cache: bool = True,
            ) -> np.ndarray:
        if self._K is not None and \
          allclose(x, self._x) and \
          allclose(y, self._y):
            return self._K
        else:
            _x = x / self.lengthscale
            _y = y / self.lengthscale
            _K = self.variance**2 * np.exp(-0.5 * self._sqdist(_x, _y))
            if cache:
                self._x = x
                self._y = y
                self._K = _K
            return _K

    def params_gradient(self) -> List[Callable]:
        """Returns the gradient of the kernel in the direction of the parameters.
        Currently no implementation for the gradient when having derivative constraints.

        Returns
        -------
        grad    : list of the gradient in the directions [variance, lengthscale1, lengthscale2, ...]
        """
        def empy(x, y): None
        grad = [empy for _ in range(self.dim)]
        grad[0] = lambda x, y: 2 / self.variance * self.make(x, y)
        for i in range(self.dim - 1):
            grad[i + 1] = lambda x, y, i=i: self.make(x, y) * (
                np.sum(make_column_vector(x[:, i])**2, 1)[:, None]
                + np.sum(make_column_vector(y[:, i])**2, 1)
                - 2 * make_column_vector(x[:, i]) @ make_row_vector(y[:, i])
                ) / self.lengthscale[i]**3
        return grad

    def dK_dx(
            self,
            x: np.ndarray,
            y: np.ndarray
            ) -> np.ndarray:
        """Derivative of the kernel with respect to the FIRST argument

        Parameters
        ----------
        x   : first argument of the kernel, numpy array
        y   : second argument of the kernel, numpy array

        Returns
        -------
        Matrix of the kernel derivative, numpy array
        """
        _x = x / self.lengthscale
        _y = y / self.lengthscale
        return -1 * self.variance**2 * np.exp(-0.5 * self._sqdist(_x, _y)) * \
            (_x / self.lengthscale - (_y / self.lengthscale).T)

    def dK_dy(
            self,
            x: np.ndarray,
            y: np.ndarray
            ) -> np.ndarray:
        """Derivative of the kernel with respect to the SECOND argument

        Parameters
        ----------
        x   : first argument of the kernel, numpy array
        y   : second argument of the kernel, numpy array

        Returns
        -------
        Matrix of the kernel derivative, numpy array
        """
        return -1 * self.dK_dx(x, y)

    def d2K_dxdy(
            self,
            x: np.ndarray,
            y: np.ndarray
            ) -> np.ndarray:
        """
        Derivative of the kernel with respect to both arguments
        Parameters
        ----------
        x   : first argument of the kernel, numpy array
        y   : second argument of the kernel, numpy array

        Returns
        -------
        Matrix of the kernel derivative, numpy array
        """
        _x = x / self.lengthscale
        _y = y / self.lengthscale
        sqdist = self._sqdist(_x, _y)
        return self.variance**2 * np.exp(-0.5 * sqdist) * (1 - sqdist) / self.lengthscale[0]**2

    def set_params(
            self,
            params: list,
            ) -> None:
        """Sets new kernel parameters.

        Parameters
        ----------
        params  : list of parameters, [variance, lengthscale1, lengthscale2, ...]
        """
        assert len(params) == self.dim, 'Number of parameters does not match kernel dimension.\
            Need {} values.'.format(self.dim)
        self.variance = params[0]
        self.lengthscale = params[1:]


class RBF(RadialBasisFunction):
    # Alias for RadialBasisFunction

    __doc__ = RadialBasisFunction.__doc__


class AsymptoticKernel(Kernel):
    """Kernel with optional UV and IR asymptotics

    The asymptotics are only applied in the first (omega) dimension.

    Parameters
    ----------
    kernel : the 'non-asymptotic' base kernel.
    blend  : one of ``BLEND_SHAPES`` ("logistic", "hill"), selecting the functional form of the
        transition weights between regions. "logistic" (default) is the original behaviour: every
        transition weight is ``softtheta``, a logistic in x itself. "hill" switches only the two
        *rising* weights -- the base-kernel weight above mu_ir, the UV-branch weight above mu_uv --
        to ``hill_softtheta``, a logistic in ln(x); the two *falling* weights (the IR-branch weight,
        the base-kernel weight below mu_uv) stay softtheta in both modes, so every large-x cutoff
        stays exponential regardless of blend -- under "hill" with the slope-matched linear width
        l*mu, so l is the width in ln(x) on both sides of a transition (docs/rewrite_plan.md section 4, "Taken
        2026-09-22 (gluon coworking ... selectable Hill blend)"). "logistic" is bit-identical to
        the kernel's pre-blend-selector behaviour.
    """

    def __init__(
            self,
            kernel: Kernel,
            blend: str = "logistic",
            ) -> None:
        self.kernel = kernel  # the 'non-asymptotic' kernel part

        if blend not in BLEND_SHAPES:
            raise ValueError(f"blend must be one of {BLEND_SHAPES}, got {blend!r}")
        self.blend = blend  # transition-weight functional form, see class docstring

        self.uv_asymptotics = lambda x: np.zeros_like(x)  # some dummy function so we avoid errors
        self.mu_uv = 1
        self.l_uv = 1
        self.uv = 0

        self.ir_asymptotics = lambda x: np.zeros_like(x)
        self.mu_ir = 1
        self.l_ir = 1
        self.ir = 0

        self._K_asymp = None
        self.dim = kernel.dim

    def _theta(
            self,
            x: np.ndarray,
            mu0: float,
            l0: float,
            sign: int,
            ) -> np.ndarray:
        """Dispatches a single transition-weight evaluation to hill_softtheta or softtheta.

        Only sign > 0 ever switches under ``blend == "hill"``: every call site below that passes a
        strictly-positive sign is exactly one of the two *rising* weights (self.uv when the UV
        branch is on is always +1; -self.ir when the IR branch is on is always +1 since self.ir is
        always -1) -- see the class docstring and the params_gradient docstring below for the
        region bookkeeping. sign <= 0 (falling weight, or the branch absent) always stays softtheta;
        under ``blend == "hill"`` a falling weight (sign < 0) uses the linear width ``l0*mu0``, which
        gives it the same slope at mu0 as the Hill rise, so l0 is the width in ln(x) on both sides
        (docs/rewrite_plan.md section 4, "Correction decided ... slope-matched falling width").
        """
        if self.blend == "hill" and sign > 0:
            return hill_softtheta(x, mu0, l0, sign)
        if self.blend == "hill" and sign < 0:
            return softtheta(x, mu0, l0 * mu0, sign)
        return softtheta(x, mu0, l0, sign)

    def _falling_mu_factor(self, x1: np.ndarray, mu0: float, l0: float) -> np.ndarray | float:
        """``c`` with ``dF/dmu0 = c * F * (1-F)`` for a falling weight F: ``1/l0`` under "logistic"
        (t = (x-mu0)/l0); ``x/(l0*mu0**2)`` under "hill", where F uses width l0*mu0 so
        t = (x-mu0)/(l0*mu0) and mu0 also enters through the width."""
        if self.blend == "hill":
            return x1 / (l0 * mu0**2)
        return 1.0 / l0

    def _falling_l_width(self, mu0: float, l0: float) -> float:
        """``w`` with ``dF/dl0 = ((x-mu0)/(l0*w)) * F * (1-F)`` for a falling weight F: ``l0`` under
        "logistic", ``l0*mu0`` (the falling weight's own linear width) under "hill"."""
        return l0 * mu0 if self.blend == "hill" else l0

    def _empty_cache(self) -> None:
        """Clear this kernel's cache and propagate to the inner kernel."""
        self._K_asymp = None
        self._x, self._y = np.array([None]), np.array([None])
        self.kernel._empty_cache()

    def add_asymptotics(
            self,
            region: str,
            asymptotics: Callable[[np.ndarray], np.ndarray]
            ) -> None:
        """Adds asymptotics to the kernel.

        Parameters
        ----------
        region      : string, 'UV' or 'IR', the region to which the asymptotics apply
        either 'UV' for ultraviolet or 'IR' for infrared
        asymptotics : function, the asymptotic function, must take numpy two numpy arrays as input
        and return a numpy array.
        """
        if region == 'UV' or region == 'uv':
            self.uv_asymptotics = asymptotics
            self.dim += 2
            self.uv = 1

        elif region == 'IR' or region == 'ir':
            self.ir_asymptotics = asymptotics
            self.dim += 2
            self.ir = -1

        else:
            raise Exception('The region for the asymptotics should be either \'UV\' or \'IR\'! ')

    def make(
            self,
            x: np.ndarray,
            y: np.ndarray,
            cache: bool = True
            ) -> np.ndarray:

        if self._K_asymp is not None and \
          allclose(x, self._x) and allclose(y, self._y):
            return self._K_asymp

        else:
            x1 = make_column_vector(x[:, 0])
            y1 = make_row_vector(y[:, 0])
            # self.ir (falling IR-branch weight, sign=self.ir) and -self.uv (falling base-kernel
            # UV-side weight, sign=-self.uv) are always <= 0 -> always softtheta via self._theta.
            # -self.ir (rising base-kernel IR-side weight) and self.uv (rising UV-branch weight)
            # are always >= 0 -> hill_softtheta under blend="hill" via self._theta.
            _K_asymp = (
                self._theta(x1, self.mu_ir, self.l_ir, self.ir) * self._theta(y1, self.mu_ir, self.l_ir, self.ir)
                * self.ir_asymptotics(x1) * self.ir_asymptotics(y1)
                + self._theta(x1, self.mu_ir, self.l_ir, -self.ir) * self._theta(y1, self.mu_ir, self.l_ir, -self.ir)
                * self.kernel(x, y, cache=cache)
                * self._theta(x1, self.mu_uv, self.l_uv, -self.uv) * self._theta(y1, self.mu_uv, self.l_uv, -self.uv)
                + self._theta(x1, self.mu_uv, self.l_uv, self.uv) * self._theta(y1, self.mu_uv, self.l_uv, self.uv)
                * self.uv_asymptotics(x1) * self.uv_asymptotics(y1)
            )

            if cache:
                self._x = x
                self._y = y
                self._K_asymp = _K_asymp
            return _K_asymp

    def set_params(
            self,
            asymp_params: List | None = None,
            kernel_params: List | None = None,
            ) -> None:
        """Change parameters of asymptotic kernel and optionally the parameters of the underlying kernel.

        Parameters
        ----------
        asymp_params  : list of parameters, [mu_uv, l_uv, mu_ir, l_ir],
        if both asymptotics are present, otherwise [mu_ir, l_ir] or [mu_uv, l_uv]
        kernel_params : list of parameters, [variance, lengthscale1, lengthscale2, ...]
        """

        if kernel_params is not None:
            self.kernel.set_params(params=kernel_params)

        if asymp_params is not None:
            if self.ir and self.uv:
                assert len(asymp_params) == 4, 'you have 4 parameters in the model, provide as many new parameters'
                self.mu_uv = asymp_params[0]
                self.l_uv = asymp_params[1]
                self.mu_ir = asymp_params[2]
                self.l_ir = asymp_params[3]

            elif self.ir:
                assert len(asymp_params) == 2, 'you have 2 parameters in the model, provide as many new parameters'
                self.mu_ir = asymp_params[0]
                self.l_ir = asymp_params[1]

            elif self.uv:
                assert len(asymp_params) == 2, 'you have 2 parameters in the model, provide as many new parameters'
                self.mu_uv = asymp_params[0]
                self.l_uv = asymp_params[1]

    def _rising_l_term(
            self,
            x1: np.ndarray,
            mu0: float,
            l0: float,
            sign: int,
            ) -> np.ndarray:
        """``t_R * (1 - R)`` where ``R = self._theta(x1, mu0, l0, sign)`` (``sign > 0``, i.e. R is
        one of the two *rising* weights) and ``t_R`` is R's own internal logit variable, so that
        ``dR/dl0 = -(t_R/l0) * R * (1-R)``: ``t_R = (x1-mu0)/l0`` under ``blend="logistic"``
        (R = softtheta), or ``t_R = (ln(x1)-ln(mu0))/l0`` under ``blend="hill"`` (R = hill_softtheta).

        The hill case is guarded at ``x1 = 0``: the analytic limit of ``t_R*(1-R)`` there is exactly
        0 (R -> 0 exponentially, beating t_R's logarithmic divergence), but a direct evaluation would
        compute ``t_R = -inf`` (from ``ln(0)``) times ``(1-R) = 1``, giving ``-inf`` there, which a
        caller then multiplies by the region's own (correctly zero) prefactor -- ``0 * (-inf) = nan``
        -- unless resolved to 0 first, here.
        """
        R = self._theta(x1, mu0, l0, sign)
        if self.blend == "hill" and sign > 0:
            with np.errstate(divide="ignore"):
                t = (np.log(x1) - np.log(mu0)) / l0
            term = t * (1.0 - R)
            return np.where(x1 == 0, 0.0, term)
        else:
            t = (x1 - mu0) / l0
            return t * (1.0 - R)

    def params_gradient(self) -> List[Callable]:
        """Analytic gradient of the asymptotic kernel w.r.t. all hyperparameters.

        Returns a list of functions ``f_i(x, y)`` such that
        ``dK_asymp / dtheta_i = f_i(x, y)``.

        Parameter ordering (identical to ``set_params`` / flat-vector convention):
            [base_kernel_params...,  mu_uv, l_uv  (if UV),  mu_ir, l_ir  (if IR)]

        Derivation
        ----------
        Every transition weight below is evaluated through ``self._theta``, which dispatches to
        ``hill_softtheta`` only for the two *rising* weights (sign > 0) when ``blend == "hill"``;
        every *falling* weight (sign <= 0) is always ``softtheta``, regardless of blend, but under
        "hill" with the linear width ``l*mu`` (slope-matched to the Hill rise), so its logit is
        ``t = (x-mu)/(l*mu)``: ``dF/dmu = (x/(l*mu^2))*F*(1-F)`` and
        ``dF/dl = ((x-mu)/(l^2*mu))*F*(1-F)`` (``_falling_mu_factor`` / ``_falling_l_width``); the
        formulas below are written for "logistic" and carry these two replacements under "hill"
        (docs/rewrite_plan.md section 4, "Taken 2026-09-22 ... selectable Hill blend"). With
            R_uv(x) = self._theta(x, mu_uv, l_uv,  uv)   (rising UV-branch weight; hill-eligible)
            F_uv(x) = self._theta(x, mu_uv, l_uv, -uv)   (falling base-kernel weight; always softtheta)
            R_ir(x) = self._theta(x, mu_ir, l_ir, -ir)   (rising base-kernel weight; hill-eligible)
            F_ir(x) = self._theta(x, mu_ir, l_ir,  ir)   (falling IR-branch weight; always softtheta)
        and the three kernel regions
            A = F_ir(x)·F_ir(y)·f_ir(x)·f_ir(y)
            B = R_ir(x)·R_ir(y)·K_rbf·F_uv(x)·F_uv(y)
            C = R_uv(x)·R_uv(y)·f_uv(x)·f_uv(y)
        every weight obeys a sigmoid-derivative identity in its own logit variable t (``t = (x-mu)/l``
        for softtheta; ``t = (ln x - ln mu)/l`` for hill_softtheta, so ``dt/dmu = -1/(l*mu)`` instead
        of ``-1/l``): ``dW/dmu = -(1/l_eff)*W*(1-W)`` (rising) / ``+(1/l)*W*(1-W)`` (falling), and
        ``dW/dl = -(t/l)*W*(1-W)`` (rising) / ``+(t/l)*W*(1-W)`` (falling), with ``l_eff = l`` under
        "logistic" or ``l*mu`` under "hill" for the rising weights only (falling weights are always
        softtheta, so their own ``l_eff`` is always plain ``l``). Because F_uv and F_ir are always
        softtheta, ``1 - F_uv`` and ``1 - F_ir`` used below are exactly the "shadow" logistic rising
        value (softtheta's own algebraic complement) even under ``blend="hill"`` -- a different
        quantity from R_uv/R_ir themselves whenever hill is active, which is exactly why the two
        blends' formulas below only coincide under "logistic" (their bit-identity gate).

        dK/dmu_uv = (1/l_uv)·B·((1-F_uv(x))+(1-F_uv(y))) − (1/l_eff_uv)·C·((1-R_uv(x))+(1-R_uv(y)))
        dK/dl_uv  = (1/l_uv²)·B·((x−mu_uv)(1-F_uv(x))+(y−mu_uv)(1-F_uv(y)))
                    − (1/l_uv)·C·(t_R_uv(x)+t_R_uv(y))          [t_R_uv = self._rising_l_term(..., uv)]
        dK/dmu_ir = (1/l_ir)·A·((1-F_ir(x))+(1-F_ir(y))) − (1/l_eff_ir)·B·((1-R_ir(x))+(1-R_ir(y)))
        dK/dl_ir  = (1/l_ir²)·A·((x−mu_ir)(1-F_ir(x))+(y−mu_ir)(1-F_ir(y)))
                    − (1/l_ir)·B·(t_R_ir(x)+t_R_ir(y))          [t_R_ir = self._rising_l_term(..., -ir)]

        The base-kernel gradients are windowed the same way the kernel itself is:
        dK/d(rbf_i) = R_ir(x)·R_ir(y)·(dK_rbf/dtheta_i)·F_uv(x)·F_uv(y)

        Under ``blend="logistic"`` every R equals its region's own ``1 - F`` (softtheta's algebraic
        complement) and every ``l_eff`` reduces to plain ``l``, reproducing the original single-blend
        formulas (and thus the original kernel matrices) exactly. When only one asymptotic region is
        active the absent weights reduce to 1 (sign=0 path, unaffected by blend), so the formulas
        remain valid throughout.
        """
        grads = []

        # ---- base-kernel parameter gradients --------------------------------
        base_grads = self.kernel.params_gradient()
        for bg in base_grads:
            def _wrap(x, y, _bg=bg):
                x1 = make_column_vector(x[:, 0])
                y1 = make_row_vector(y[:, 0])
                tau_x = self._theta(x1, self.mu_ir, self.l_ir, -self.ir)   # R_ir(x)
                tau_y = self._theta(y1, self.mu_ir, self.l_ir, -self.ir)
                sig_x = self._theta(x1, self.mu_uv, self.l_uv, -self.uv)   # F_uv(x)
                sig_y = self._theta(y1, self.mu_uv, self.l_uv, -self.uv)
                return tau_x * tau_y * _bg(x, y) * sig_x * sig_y
            grads.append(_wrap)

        # ---- UV asymptotic parameter gradients: mu_uv, l_uv ----------------
        if self.uv:
            def _dK_dmu_uv(x, y):
                x1 = make_column_vector(x[:, 0])
                y1 = make_row_vector(y[:, 0])
                tau_x = self._theta(x1, self.mu_ir, self.l_ir, -self.ir)
                tau_y = self._theta(y1, self.mu_ir, self.l_ir, -self.ir)
                R_x = self._theta(x1, self.mu_uv, self.l_uv,  self.uv)     # rising UV-branch weight
                R_y = self._theta(y1, self.mu_uv, self.l_uv,  self.uv)
                F_x = self._theta(x1, self.mu_uv, self.l_uv, -self.uv)     # falling base-kernel weight
                F_y = self._theta(y1, self.mu_uv, self.l_uv, -self.uv)
                K_rbf = self.kernel(x, y)
                f_x   = self.uv_asymptotics(x1)
                f_y   = self.uv_asymptotics(y1)
                B = tau_x * tau_y * K_rbf * F_x * F_y
                C = R_x * R_y * f_x * f_y
                # Rising weight's own dt/dmu normalization: -1/l (logistic) or -1/(l*mu) (hill).
                l_eff = self.l_uv * self.mu_uv if self.blend == "hill" else self.l_uv
                if self.blend == "hill":  # Falling weight's width l*mu also depends on mu_uv.
                    return B * (self._falling_mu_factor(x1, self.mu_uv, self.l_uv) * (1.0 - F_x)
                                + self._falling_mu_factor(y1, self.mu_uv, self.l_uv) * (1.0 - F_y)) \
                        - (1.0 / l_eff) * C * ((1.0 - R_x) + (1.0 - R_y))
                return (1.0 / self.l_uv) * B * ((1.0 - F_x) + (1.0 - F_y)) \
                    - (1.0 / l_eff) * C * ((1.0 - R_x) + (1.0 - R_y))

            def _dK_dl_uv(x, y):
                x1 = make_column_vector(x[:, 0])
                y1 = make_row_vector(y[:, 0])
                tau_x = self._theta(x1, self.mu_ir, self.l_ir, -self.ir)
                tau_y = self._theta(y1, self.mu_ir, self.l_ir, -self.ir)
                F_x = self._theta(x1, self.mu_uv, self.l_uv, -self.uv)
                F_y = self._theta(y1, self.mu_uv, self.l_uv, -self.uv)
                R_x = self._theta(x1, self.mu_uv, self.l_uv,  self.uv)
                R_y = self._theta(y1, self.mu_uv, self.l_uv,  self.uv)
                K_rbf = self.kernel(x, y)
                f_x   = self.uv_asymptotics(x1)
                f_y   = self.uv_asymptotics(y1)
                dx    = x1 - self.mu_uv
                dy    = y1 - self.mu_uv
                B = tau_x * tau_y * K_rbf * F_x * F_y
                C = R_x * R_y * f_x * f_y
                tR_x = self._rising_l_term(x1, self.mu_uv, self.l_uv, self.uv)  # t_R*(1-R), x=0-safe
                tR_y = self._rising_l_term(y1, self.mu_uv, self.l_uv, self.uv)
                if self.blend == "hill":  # Falling weight's linear width is l_uv*mu_uv.
                    w_fall = self._falling_l_width(self.mu_uv, self.l_uv)
                    return (1.0 / (self.l_uv * w_fall)) * B * (dx * (1.0 - F_x) + dy * (1.0 - F_y)) \
                        - (1.0 / self.l_uv) * C * (tR_x + tR_y)
                return (1.0 / self.l_uv**2) * B * (dx * (1.0 - F_x) + dy * (1.0 - F_y)) \
                    - (1.0 / self.l_uv) * C * (tR_x + tR_y)

            grads.extend([_dK_dmu_uv, _dK_dl_uv])

        # ---- IR asymptotic parameter gradients: mu_ir, l_ir ----------------
        if self.ir:
            def _dK_dmu_ir(x, y):
                x1  = make_column_vector(x[:, 0])
                y1  = make_row_vector(y[:, 0])
                R_x = self._theta(x1, self.mu_ir, self.l_ir, -self.ir)    # rising base-kernel weight
                R_y = self._theta(y1, self.mu_ir, self.l_ir, -self.ir)
                F_x = self._theta(x1, self.mu_ir, self.l_ir,  self.ir)    # falling IR-branch weight
                F_y = self._theta(y1, self.mu_ir, self.l_ir,  self.ir)
                sm_x = self._theta(x1, self.mu_uv, self.l_uv, -self.uv)
                sm_y = self._theta(y1, self.mu_uv, self.l_uv, -self.uv)
                K_rbf = self.kernel(x, y)
                f_x  = self.ir_asymptotics(x1)
                f_y  = self.ir_asymptotics(y1)
                A = F_x * F_y * f_x * f_y
                B = R_x * R_y * K_rbf * sm_x * sm_y
                l_eff = self.l_ir * self.mu_ir if self.blend == "hill" else self.l_ir
                if self.blend == "hill":  # Falling weight's width l*mu also depends on mu_ir.
                    return A * (self._falling_mu_factor(x1, self.mu_ir, self.l_ir) * (1.0 - F_x)
                                + self._falling_mu_factor(y1, self.mu_ir, self.l_ir) * (1.0 - F_y)) \
                        - (1.0 / l_eff) * B * ((1.0 - R_x) + (1.0 - R_y))
                return (1.0 / self.l_ir) * A * ((1.0 - F_x) + (1.0 - F_y)) \
                    - (1.0 / l_eff) * B * ((1.0 - R_x) + (1.0 - R_y))

            def _dK_dl_ir(x, y):
                x1  = make_column_vector(x[:, 0])
                y1  = make_row_vector(y[:, 0])
                R_x = self._theta(x1, self.mu_ir, self.l_ir, -self.ir)
                R_y = self._theta(y1, self.mu_ir, self.l_ir, -self.ir)
                F_x = self._theta(x1, self.mu_ir, self.l_ir,  self.ir)
                F_y = self._theta(y1, self.mu_ir, self.l_ir,  self.ir)
                sm_x = self._theta(x1, self.mu_uv, self.l_uv, -self.uv)
                sm_y = self._theta(y1, self.mu_uv, self.l_uv, -self.uv)
                K_rbf = self.kernel(x, y)
                f_x  = self.ir_asymptotics(x1)
                f_y  = self.ir_asymptotics(y1)
                dx   = x1 - self.mu_ir
                dy   = y1 - self.mu_ir
                A = F_x * F_y * f_x * f_y
                B = R_x * R_y * K_rbf * sm_x * sm_y
                tR_x = self._rising_l_term(x1, self.mu_ir, self.l_ir, -self.ir)  # t_R*(1-R), x=0-safe
                tR_y = self._rising_l_term(y1, self.mu_ir, self.l_ir, -self.ir)
                if self.blend == "hill":  # Falling weight's linear width is l_ir*mu_ir.
                    w_fall = self._falling_l_width(self.mu_ir, self.l_ir)
                    return (1.0 / (self.l_ir * w_fall)) * A * (dx * (1.0 - F_x) + dy * (1.0 - F_y)) \
                        - (1.0 / self.l_ir) * B * (tR_x + tR_y)
                return (1.0 / self.l_ir**2) * A * (dx * (1.0 - F_x) + dy * (1.0 - F_y)) \
                    - (1.0 / self.l_ir) * B * (tR_x + tR_y)

            grads.extend([_dK_dmu_ir, _dK_dl_ir])

        return grads


class Matern12(Kernel):
    """Matern-1/2 kernel

    Parameters
    ----------
    variance    : float, variance of the kernel
    lengthscale : float or list of floats, lengthscale of the kernel

    Output: variance^2 exp(-|x - y| / lengthscale)
    """
    def __init__(
            self,
            variance: float,
            lengthscale: float | list[float]
            ) -> None:
        super().__init__()
        self.variance = variance
        if type(lengthscale) is float or type(lengthscale) is int:
            self.dim = 2
            self.lengthscale = [1.*lengthscale]
        elif type(lengthscale) is list:
            self.dim = len(lengthscale) + 1
            self.lengthscale = lengthscale

    def make(
            self,
            x: np.ndarray,
            y: np.ndarray,
            cache: bool = True,
            ) -> np.ndarray:
        if self._K is not None and \
          allclose(x, self._x) and \
          allclose(y, self._y):
            return self._K
        else:
            _x = x / self.lengthscale
            _y = y / self.lengthscale
            _K = self.variance**2 * np.exp(-np.sqrt(self._sqdist(_x, _y)))
            if cache:
                self._x = x
                self._y = y
                self._K = _K
            return _K

    def set_params(
            self,
            params: List
            ) -> None:
        """Sets new kernel parameters.

        Parameters
        ----------
        params  : list of parameters, [variance, lengthscale1, lengthscale2, ...]
        """

        assert len(params) == self.dim, 'Number of parameters does not match kernel dimension.\
            Need {} values.'.format(self.dim)
        self.variance = params[0]
        self.lengthscale = params[1:]


class Matern32(Kernel):
    """Matern-3/2 kernel

    Parameters
    ----------
    variance    : float, variance of the kernel
    lengthscale : float or list of floats, lengthscale of the kernel

    Output: variance^2 (1 + sqrt(3) |x - y| / lengthscale) exp(-sqrt(3) |x - y| / lengthscale)
    """
    def __init__(
            self,
            variance: float,
            lengthscale: float | list[float]
            ) -> None:
        super().__init__()
        self.variance = variance
        if type(lengthscale) is float or type(lengthscale) is int:
            self.dim = 2
            self.lengthscale = [1.*lengthscale]
        elif type(lengthscale) is list:
            self.dim = len(lengthscale) + 1
            self.lengthscale = lengthscale

    def make(
            self,
            x: np.ndarray,
            y: np.ndarray,
            cache: bool = True,
            ) -> np.ndarray:
        if self._K is not None and \
          allclose(x, self._x) and \
          allclose(y, self._y):
            return self._K
        else:
            _x = x / self.lengthscale
            _y = y / self.lengthscale
            dist = np.sqrt(3 * self._sqdist(_x, _y))
            _K = self.variance**2 * (1 + dist) * np.exp(-dist)
            if cache:
                self._x = x
                self._y = y
                self._K = _K
            return _K

    def params_gradient(self) -> List[Callable]:
        """Returns the gradient of the kernel in the direction of the parameters.
        Currently no implementation for the gradient when having derivative constraints.

        Returns
        -------
        grad    : list of the gradient in the directions [variance, lengthscale1, lengthscale2, ...]
        """
        def empy(x, y): None
        grad = [empy for _ in range(self.dim)]
        grad[0] = lambda x, y: 2 / self.variance * self.make(x, y)
        for i in range(self.dim - 1):
            grad[i + 1] = lambda x, y, i=i: 3 * self.variance**2 * np.exp(
                -np.sqrt(3 * self._sqdist(x / self.lengthscale, y / self.lengthscale))
                ) * (
                np.sum(make_column_vector(x[:, i])**2, 1)[:, None]
                + np.sum(make_column_vector(y[:, i])**2, 1)
                - 2 * make_column_vector(x[:, i]) @ make_row_vector(y[:, i])
                ) / self.lengthscale[i]**3
        return grad

    def dK_dx(
            self,
            x: np.ndarray,
            y: np.ndarray
            ) -> np.ndarray:
        """Derivative of the kernel with respect to the FIRST argument

        Parameters
        ----------
        x   : first argument of the kernel, numpy array
        y   : second argument of the kernel, numpy array

        Returns
        -------
        Matrix of the kernel derivative, numpy array
        """
        _x = x / self.lengthscale
        _y = y / self.lengthscale
        dist = np.sqrt(3 * self._sqdist(_x, _y))
        return -3 * self.variance**2 * np.exp(-dist) * \
            (_x / self.lengthscale - (_y / self.lengthscale).T)

    def dK_dy(
            self,
            x: np.ndarray,
            y: np.ndarray
            ) -> np.ndarray:
        """Derivative of the kernel with respect to the SECOND argument

        Parameters
        ----------
        x   : first argument of the kernel, numpy array
        y   : second argument of the kernel, numpy array

        Returns
        -------
        Matrix of the kernel derivative, numpy array
        """
        return -1 * self.dK_dx(x, y)

    def d2K_dxdy(
            self,
            x: np.ndarray,
            y: np.ndarray
            ) -> np.ndarray:
        """
        Derivative of the kernel with respect to both arguments
        Parameters
        ----------
        x   : first argument of the kernel, numpy array
        y   : second argument of the kernel, numpy array

        Returns
        -------
        Matrix of the kernel derivative, numpy array
        """
        _x = x / self.lengthscale
        _y = y / self.lengthscale
        dist = np.sqrt(3 * self._sqdist(_x, _y))
        return 3 * self.variance**2 * (1 - dist) * np.exp(-dist) / self.lengthscale[0]**2

    def set_params(
            self,
            params: List
            ) -> None:
        """Sets new kernel parameters.

        Parameters
        ----------
        params  : list of parameters, [variance, lengthscale1, lengthscale2, ...]
        """
        assert len(params) == self.dim, 'Number of parameters does not match kernel dimension.\
            Need {} values.'.format(self.dim)
        self.variance = params[0]
        self.lengthscale = params[1:]


class Matern52(Kernel):
    """Matern-5/2 kernel

    Parameters
    ----------
    variance    : float, variance of the kernel
    lengthscale : float or list of floats, lengthscale of the kernel

    Output: variance^2 (1 + sqrt(5) |x - y| / lengthscale + 5 |x - y|^2 / (3 lengthscale^2))
    exp(-sqrt(5) |x - y| / lengthscale)
    """
    def __init__(
            self,
            variance: float,
            lengthscale: float | list[float]
            ) -> None:
        super().__init__()
        self.variance = variance
        if type(lengthscale) is float or type(lengthscale) is int:
            self.dim = 2
            self.lengthscale = [1.*lengthscale]
        elif type(lengthscale) is list:
            self.dim = len(lengthscale) + 1
            self.lengthscale = lengthscale

    def make(
            self,
            x: np.ndarray,
            y: np.ndarray,
            cache: bool = True,
            ) -> np.ndarray:
        if self._K is not None and \
          allclose(x, self._x) and \
          allclose(y, self._y):
            return self._K
        else:
            _x = x / self.lengthscale
            _y = y / self.lengthscale
            dist = np.sqrt(5 * self._sqdist(_x, _y))
            _K = self.variance**2 * (1 + dist + dist**2 / 3) * np.exp(-dist)
            if cache:
                self._x = x
                self._y = y
                self._K = _K
            return _K

    def params_gradient(self) -> List[Callable]:
        """Returns the gradient of the kernel in the direction of the parameters.
        Currently no implementation for the gradient when having derivative constraints.

        Returns
        -------
        grad    : list of the gradient in the directions [variance, lengthscale1, lengthscale2, ...]
        """
        def empy(x, y): None
        grad = [empy for _ in range(self.dim)]
        grad[0] = lambda x, y: 2 / self.variance * self.make(x, y)
        for i in range(self.dim - 1):
            grad[i + 1] = lambda x, y, i=i: (5. / 3.) * self.variance**2 * (
                1 + np.sqrt(5 * self._sqdist(x / self.lengthscale, y / self.lengthscale))
                ) * np.exp(
                -np.sqrt(5 * self._sqdist(x / self.lengthscale, y / self.lengthscale))
                ) * (
                np.sum(make_column_vector(x[:, i])**2, 1)[:, None]
                + np.sum(make_column_vector(y[:, i])**2, 1)
                - 2 * make_column_vector(x[:, i]) @ make_row_vector(y[:, i])
                ) / self.lengthscale[i]**3
        return grad

    def dK_dx(
            self,
            x: np.ndarray,
            y: np.ndarray
            ) -> np.ndarray:
        """Derivative of the kernel with respect to the FIRST argument

        Parameters
        ----------
        x   : first argument of the kernel, numpy array
        y   : second argument of the kernel, numpy array

        Returns
        -------
        Matrix of the kernel derivative, numpy array
        """
        _x = x / self.lengthscale
        _y = y / self.lengthscale
        dist = np.sqrt(5 * self._sqdist(_x, _y))
        return -(5. / 3.) * self.variance**2 * (1 + dist) * np.exp(-dist) * \
            (_x / self.lengthscale - (_y / self.lengthscale).T)

    def dK_dy(
            self,
            x: np.ndarray,
            y: np.ndarray
            ) -> np.ndarray:
        """Derivative of the kernel with respect to the SECOND argument

        Parameters
        ----------
        x   : first argument of the kernel, numpy array
        y   : second argument of the kernel, numpy array

        Returns
        -------
        Matrix of the kernel derivative, numpy array
        """
        return -1 * self.dK_dx(x, y)

    def d2K_dxdy(
            self,
            x: np.ndarray,
            y: np.ndarray
            ) -> np.ndarray:
        """
        Derivative of the kernel with respect to both arguments
        Parameters
        ----------
        x   : first argument of the kernel, numpy array
        y   : second argument of the kernel, numpy array

        Returns
        -------
        Matrix of the kernel derivative, numpy array
        """
        _x = x / self.lengthscale
        _y = y / self.lengthscale
        dist = np.sqrt(5 * self._sqdist(_x, _y))
        return (5. / 3.) * self.variance**2 * (1 + dist - dist**2) * np.exp(-dist) \
            / self.lengthscale[0]**2

    def set_params(
            self,
            params: List
            ) -> None:
        """Sets new kernel parameters.

        Parameters
        ----------
        params  : list of parameters, [variance, lengthscale1, lengthscale2, ...]
        """
        assert len(params) == self.dim, 'Number of parameters does not match kernel dimension.\
            Need {} values.'.format(self.dim)
        self.variance = params[0]
        self.lengthscale = params[1:]

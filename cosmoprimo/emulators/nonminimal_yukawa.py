r"""
The non-minimal Yukawa model, without a Boltzmann code: its background, the tables mochi_class takes, the quasi-static
source of fkptjax's kernels and its box.

The model (DESI-DR2-MG ``YukawaBasis/Nonminimal_Yukawa_basis.md``, ``YukawaBasis/plan.md``; 2026-12-23). A Horndeski
theory with :math:`\alpha_T = 0`, the conformal coupling :math:`\alpha_B = -\alpha_M`, :math:`c_s^2 = 1`, and two
numbers, the strength :math:`a_{t0} \geq 0` and the transition scale :math:`\kappa_0`:

.. math::

    \alpha_t(a) = a_{t0}\, \Omega_\phi(a), \qquad k_\star(a) = \kappa_0\, a H(a), \qquad
    \mu(k, a) = \frac{1}{M_\ast^2} \left[1 + \alpha_t \frac{k^2}{k^2 + k_\star^2}\right], \qquad \Sigma = \frac{1}{M_\ast^2} .

The scalar is all of the dark energy and its density is derived, not given: with :math:`u = \Omega_\phi`,
:math:`e = 1 + w_\phi`, :math:`S = (\rho + p)_{\rm tot} / \rho_{\rm crit}`, :math:`P = p_{\rm tot}' / \rho_{\rm crit}`
(a prime is :math:`d/d\ln a`), :math:`K = \kappa_0^2`, :math:`\hat m = \alpha_M / u` and
:math:`R = \ln M_\ast^2 / u`,

.. math::

    \hat m = -\frac{9\, a_{t0}\, (S + P)}{K - \tfrac92 S (1 - 3 a_{t0} u)}, \qquad R' + 3 (S - e) R = \hat m, \qquad
    D_{\rm kin} = c_s^2 D_{\rm kin} = \frac{\hat m^2 u}{2 a_{t0}},

    3 \left(1 + \tfrac12 u \hat m\right) e = -\hat m - \tfrac12 \hat m^2 u + \frac{\hat m^2}{2 a_{t0}} - \tfrac32 S_o \hat m
        + 3 S_o \frac{{\rm expm1}(-u R)}{u} + 3 (S - e) \hat m + \hat m' ,

the first from :math:`k_\star^2 / (aH)^2 = \mu_p / (c_s^2 D_{\rm kin})` of mochi_class' quasi-static coefficients, the
last the braiding equation of its stable basis with :math:`\alpha_B = -\alpha_M`, divided by :math:`u`
(:math:`S_o` is :math:`S` without the scalar). Every function here is of order :math:`1 / \kappa_0^2` and smooth at
all times; to leading order :math:`\alpha_M = -9 a_{t0} u \Omega_m / K`, :math:`\ln M_\ast^2 = -3 a_{t0} u / K`,
:math:`D_{\rm kin} = 81 a_{t0} u \Omega_m^2 / 2 K^2`, :math:`1 + w_\phi = (3 a_{t0} \Omega_m / 2K)(1 + 9u)`: the
background is :math:`\Lambda`\ CDM to :math:`a_{t0} / \kappa_0^2`, the model a Yukawa force of comoving range
:math:`1 / k_\star` on it.

How it is solved (:func:`solve`). The last equation is :math:`e = G(e)` with
:math:`G = e_{\rm smooth} - (3 a_{t0} u / K)\, e'' + \dots`: an oscillator of frequency
:math:`\sqrt{K / 3 a_{t0} u}` per e-fold around the smooth solution, which is the model. The note's scheme,
:math:`e \leftarrow G(e)` from :math:`e = 0`, is an expansion in :math:`(3 a_{t0} u / K)\, d^2/d\ln a^2` and diverges
on the nodes once :math:`a_{t0} / \kappa_0^2` exceeds about :math:`2 \times 10^{-4}` (:math:`\kappa_0 < 120` at
:math:`a_{t0} = 3`). Here :math:`e - G(e) = 0` is solved by Newton's method on Chebyshev nodes over
:math:`\ln a \in [-6.5, 0.2]` (the Jacobian by differences, chord steps): a polynomial cannot follow the oscillation at
early times, where its frequency diverges, so the collocation solution is the smooth one. Measured 2026-12-23
(``YukawaBasis/nonminimal_2026-12-23/``): the note's reference model to 14 digits; the exact stiff integration of the
four first-order equations (``derived_background_2026-12-19/derived_bg2.py``) to :math:`3 \times 10^{-5}` in
:math:`\alpha_M`, :math:`D_{\rm kin}` where that runs; converged for :math:`a_{t0}` from :math:`10^{-5}` to 10 and
:math:`\kappa_0` from 30 to 600 over the cosmologies of the production box; 0.6 s a model. numpy, not jax: it runs
once per Boltzmann call.

What is here:

- :class:`Species`, :func:`species`: everything but the scalar (one massive-neutrino mass at most);
- :func:`solve`: the history on a :math:`\ln a` grid;
- :func:`tables`: the arrays of mochi_class' ``gravity_model = stable_params`` and ``expansion_model = rho_de``, and
  the braiding today (``cosmoprimo.mochiclassy`` hands them over for ``gravity_model='nonminimal_yukawa'``);
- :func:`eft_finite_coefficients`, :func:`eft_interpolators`: the quasi-static source of fkptjax,
  :math:`\mu = h_1 (D_0 + N_5 k^2) / (D_0 + N_3 k^2)` with :math:`h_1 = 1 / M_\ast^2`, :math:`D_0 = k_\star^2`,
  :math:`N_3 = 1`, :math:`N_5 = 1 + \alpha_t`: no pole, at any time;
- :func:`growth`: the quasi-static growth of cold matter relative to GR, :math:`D(k, z)` and :math:`f(k, z)`
  (mochi_class' own to :math:`4 \times 10^{-5}` for :math:`a_{t0} \leq 0.1` and to under 1% of the modification up to
  :math:`a_{t0} = 3`);
- :func:`stable`, :func:`a_t0_max`: the box. The model is stable by construction (:math:`D_{\rm kin} > 0`,
  :math:`c_s^2 = 1`, :math:`M_\ast^2 > 0`, a positive mass term) and mochi_class runs it over the whole box; what
  :func:`stable` keeps out is the prior's edge, :math:`a_{t0} \leq 2 + \kappa_0 / 75` for
  :math:`30 \leq \kappa_0 \leq 600` (the user's decision of 2026-12-23).
"""

import numpy as np
from numpy.polynomial import Chebyshev as Ch
from numpy.polynomial import chebyshev as cheb

from ..jax import numpy_jax
from .mochiclass import omega_g, T_NCDM_DEFAULT, XNOW, _H0_OVER_H

__all__ = ['Species', 'species', 'solve', 'tables', 'eft_finite_coefficients', 'eft_interpolators', 'de_interpolators', 'fkpt_interpolators',
           'growth', 'stable', 'a_t0_max', 'A_T0_MIN', 'KAPPA0_RANGE', 'X_TABLE', 'XNOW']

_k_B_over_eV_ = 8.617333262e-5      # K^-1 eV

#: Smallest strength handed to the solver: below it the model is run at this value. GR is the limit a_t0 -> 0, where
#: every function of the stable basis vanishes with a_t0 while their ratios stay fixed; a tables run at a_t0 = 1e-5
#: differs from mochi_class' GR run by 3e-6 in P_cb (2026-12-23), so 1e-6 is GR for every purpose.
A_T0_MIN = 1e-6
#: The prior's range of kappa0 = k_star / aH: k_star today from 0.01 to 0.2 h/Mpc.
KAPPA0_RANGE = (30., 600.)
#: The ln a grid of the arrays handed to mochi_class: 200 points on [-5, -3) and 3000 on [-3, 0] (pyclass' argument
#: buffer holds about three such arrays at 17 digits). mochi_class runs GR before z = 99 (ln a = -4.6).
X_TABLE = np.concatenate([np.linspace(-5., -3., 200, endpoint=False), np.linspace(-3., 0., 3000)])
_DOMAIN = (-6.5, 0.2)


def a_t0_max(kappa0):
    """The upper edge of the strength at this ``kappa0``: ``2 + kappa0 / 75`` (2.4 at 30, 10 at 600)."""
    return 2. + kappa0 / 75.


def stable(a_t0=None, lnkappa0=None, kappa0=None, a_t0_frac=None):
    """
    Whether ``(a_t0, kappa0)`` is in the model's box: ``0 <= a_t0 <= 2 + kappa0 / 75`` and ``30 <= kappa0 <= 600``.
    Give ``kappa0`` or its logarithm, and ``a_t0`` or ``a_t0_frac``, its fraction of the edge (the box is then the
    rectangle ``0 <= a_t0_frac <= 1``). Array-agnostic (numpy or jax), so it serves as an emulator's predicate and
    inside a traced prior. The model itself is stable everywhere in the box.
    """
    if (kappa0 is None) == (lnkappa0 is None):
        raise TypeError('give one of kappa0 and lnkappa0')
    if (a_t0 is None) == (a_t0_frac is None):
        raise TypeError('give one of a_t0 and a_t0_frac')
    strength = a_t0_frac if a_t0 is None else a_t0
    xnp = numpy_jax(strength, lnkappa0 if kappa0 is None else kappa0)
    strength = xnp.asarray(strength, dtype='f8')
    kappa0 = xnp.exp(xnp.asarray(lnkappa0, dtype='f8')) if kappa0 is None else xnp.asarray(kappa0, dtype='f8')
    # a hair of slack on the edges that go through kappa0: exp(log(30)) is not 30 to the last digit
    top = 1. if a_t0 is None else a_t0_max(kappa0)
    return ((strength >= 0.) & (strength <= top * (1. + 1e-12))
            & (kappa0 >= KAPPA0_RANGE[0] * (1. - 1e-12)) & (kappa0 <= KAPPA0_RANGE[1] * (1. + 1e-12)))


class Species(object):
    """Everything but the scalar: ``rho``, ``p``, ``dp`` (= dp / dln a) at x = ln a, in units of the critical density
    today, for any x (also a > 1, where the solver's nodes reach)."""

    def __init__(self, Omega_cb, Omega_g, Omega_ur=0., m_ncdm=0., deg_ncdm=1., T_cmb=2.7255, T_ncdm=T_NCDM_DEFAULT, nq=96):
        from scipy.special import roots_laguerre
        self.Omega_cb, self.Omega_g, self.Omega_ur = float(Omega_cb), float(Omega_g), float(Omega_ur)
        self.m_ncdm = float(m_ncdm) if m_ncdm and deg_ncdm else 0.
        if self.m_ncdm:
            self._q, w = roots_laguerre(nq)
            self._w = w / (1. + np.exp(-self._q))            # int_0^inf g(q) / (e^q + 1) dq = sum w g(q)
            self._mu = self.m_ncdm / (_k_B_over_eV_ * T_cmb * T_ncdm)
            # rho_ncdm / rho_g = (15 / pi^4) deg (T_ncdm / T_cmb)^4 a^-4 Irho(a M), as CLASS
            self._norm = self.Omega_g * float(deg_ncdm) * 15. / np.pi**4 * T_ncdm**4

    def _ncdm(self, x):
        a = np.exp(x)[:, None]
        q, w = self._q[None, :], self._w[None, :]
        eps = np.sqrt(q**2 + (self._mu * a)**2)
        pre = self._norm * a[:, 0]**-4
        rho = pre * np.sum(w * q**2 * eps, axis=1)
        p = pre * np.sum(w * q**4 / eps, axis=1) / 3.
        dp = -4. * p - pre * np.sum(w * q**4 * (self._mu * a)**2 / eps**3, axis=1) / 3.
        return rho, p, dp

    def __call__(self, x):
        x = np.asarray(x, dtype='f8')
        a = np.exp(x)
        rad = (self.Omega_g + self.Omega_ur) * a**-4
        rho, p, dp = self.Omega_cb * a**-3 + rad, rad / 3., -4. * rad / 3.
        if self.m_ncdm:
            rn, pn, dpn = (v.reshape(x.shape) for v in self._ncdm(x.ravel()))
            rho, p, dp = rho + rn, p + pn, dp + dpn
        return rho, p, dp

    def rho0(self):
        return float(self(0.)[0])


def species(h=0.6736, omega_b=0.02237, omega_cdm=0.12, m_ncdm=0.06, deg_ncdm=1., T_ncdm=T_NCDM_DEFAULT, N_ur=2.0328, T_cmb=2.7255):
    """The :class:`Species` of a cosmology, in the arguments of ``cosmoprimo.emulators.mochiclass.background``."""
    h2 = float(h)**2
    Omega_g = float(omega_g(T_cmb)) / h2
    return Species((float(omega_b) + float(omega_cdm)) / h2, Omega_g, Omega_ur=float(N_ur) * 7. / 8. * (4. / 11.)**(4. / 3.) * Omega_g,
                   m_ncdm=float(m_ncdm), deg_ncdm=float(deg_ncdm), T_cmb=float(T_cmb), T_ncdm=float(T_ncdm))


def _nodes(n, domain):
    lo, hi = domain
    return np.sort(np.cos(np.pi * (np.arange(n) + 0.5) / n)) * 0.5 * (hi - lo) + 0.5 * (hi + lo)


def solve(a_t0, kappa0, x=X_TABLE, n=96, tol=1e-13, sp=None, **cosmo):
    r"""
    The smooth history of the model on the :math:`\ln a` grid ``x`` (default :data:`X_TABLE`).

    Parameters
    ----------
    a_t0 : float
        The strength, :math:`\alpha_t = a_{t0} \Omega_\phi`; below :data:`A_T0_MIN` it is set to that value.
    kappa0 : float
        :math:`k_\star / aH`.
    n : int, default=96
        Chebyshev nodes over :math:`\ln a \in [-6.5, 0.2]` (128 changes the result by :math:`10^{-12}`).
    sp : Species, optional
        Everything but the scalar; default: :func:`species` of ``cosmo`` (``h``, ``omega_b``, ``omega_cdm``,
        ``m_ncdm``, ``deg_ncdm``, ``T_ncdm``, ``N_ur``, ``T_cmb``).

    Returns
    -------
    dict
        On ``x``: ``wplus`` (:math:`1 + w_\phi`), ``rho_de`` (:math:`\rho_\phi / \rho_{\phi 0}`), ``E2``, ``u``
        (:math:`\Omega_\phi`), ``S``, ``T`` (:math:`\alpha_t`), ``alpha_M``, ``alpha_B``, ``Q``
        (:math:`D_{\rm kin}`, with :math:`c_s^2 = 1`), ``L`` (:math:`\ln M_\ast^2`), ``Fm1`` (:math:`M_\ast^2 - 1`),
        ``kstar`` (:math:`h`/Mpc), ``Omega_cb``; and ``steps`` (the residuals of the Newton steps), ``residual``.

    Raises
    ------
    ValueError
        If the Newton solve does not reach :math:`10^{-8}` of the size of :math:`1 + w_\phi`.
    """
    if sp is None:
        sp = species(**cosmo)
    elif cosmo:
        raise TypeError('give sp or the cosmology, not both')
    a_t0 = max(float(a_t0), A_T0_MIN)
    kappa0 = float(kappa0)
    K = kappa0**2
    lo, hi = _DOMAIN
    t = _nodes(n, _DOMAIN)
    Ophi0 = 1. - sp.rho0()
    xi_t = (2. * t - (hi + lo)) / (hi - lo)
    V = cheb.chebvander(xi_t, n)
    dV = np.column_stack([cheb.chebval(xi_t, cheb.chebder(np.eye(n + 1)[i])) if i else np.zeros(n) for i in range(n + 1)]) * 2. / (hi - lo)
    V_lo = cheb.chebvander(np.array([-1.]), n)[0]

    def fit(y):
        return Ch.fit(t, y, n - 1, domain=_DOMAIN)

    def state(s, ef):
        s = np.asarray(s, dtype='f8')
        prim = ef.integ()
        e, de = ef(s), ef.deriv()(s)
        r = np.exp(3. * (prim(0.) - prim(s)))
        rho_o, p_o, dp_o = sp(s)
        E2 = rho_o + Ophi0 * r
        u = Ophi0 * r / E2
        So = (rho_o + p_o) / E2
        S = So + u * e
        P = dp_o / E2 + u * (de + 3. * e * (1. - e))
        T = a_t0 * u
        mh = -9. * a_t0 * (S + P) / (K - 4.5 * S * (1. - 3. * T))
        return dict(e=e, r=r, E2=E2, u=u, So=So, S=S, T=T, mh=mh)

    def update(ef):
        v = state(t, ef)
        mhf = fit(v['mh'])
        dmh = mhf.deriv()(t)
        # R = ln M_*^2 / u: collocation of R' + 3 (S - e) R = mh, with the regular solution at the early end
        w = state(np.array([lo]), ef)
        slope = float(mhf.deriv()(lo) / mhf(lo))
        mat = np.vstack([dV + 3. * (v['S'] - v['e'])[:, None] * V, V_lo])
        rhs = np.concatenate([v['mh'], [float(w['mh'][0]) / (3. * float(w['S'][0] - w['e'][0]) + slope)]])
        Rf = Ch(np.linalg.solve(mat, rhs), domain=_DOMAIN)
        R = Rf(t)
        z = -v['u'] * R
        with np.errstate(invalid='ignore', divide='ignore'):
            ex = np.where(np.abs(z) < 1e-10, 1. + 0.5 * z, np.expm1(z) / np.where(z == 0., 1., z))     # expm1(z) / z
        e_new = (-v['mh'] - 0.5 * v['mh']**2 * v['u'] + v['mh']**2 / (2. * a_t0) - 1.5 * v['So'] * v['mh'] - 3. * v['So'] * R * ex
                 + 3. * (v['S'] - v['e']) * v['mh'] + dmh) / (3. * (1. + 0.5 * v['u'] * v['mh']))
        return fit(e_new), Rf

    def G(e_nodes):
        return update(fit(e_nodes))[0](t)

    e_nodes = G(np.zeros(n))                       # leading order
    scale = float(np.abs(e_nodes).max())

    def jacobian(e0, g0):
        h = 1e-6 * scale
        J = np.empty((n, n))
        for j in range(n):
            d = e0.copy()
            d[j] += h
            J[:, j] = -(G(d) - g0) / h
        J[np.diag_indices(n)] += 1.
        return J

    steps = []
    g = G(e_nodes)
    res = e_nodes - g
    J = jacobian(e_nodes, g)
    renewed = 0
    for _ in range(40):
        steps.append(float(np.abs(res).max()))
        if steps[-1] < tol * scale:
            break
        trial = e_nodes - np.linalg.solve(J, res)
        g_trial = G(trial)
        res_trial = trial - g_trial
        better = np.all(np.isfinite(res_trial)) and np.abs(res_trial).max() < 0.5 * steps[-1]
        if not better:
            if steps[-1] < 1e-9 * scale or renewed >= 3:
                break                              # at the rounding floor of G, or not converging (checked below)
            J = jacobian(e_nodes, g)               # the chord has gone stale: renew at the current point
            renewed += 1
            trial = e_nodes - np.linalg.solve(J, res)
            g_trial = G(trial)
            res_trial = trial - g_trial
            if not (np.all(np.isfinite(res_trial)) and np.abs(res_trial).max() < steps[-1]):
                break
        e_nodes, g, res = trial, g_trial, res_trial
    if not (np.isfinite(steps[-1]) and steps[-1] < 1e-8 * scale):
        raise ValueError('nonminimal_yukawa: no smooth history for a_t0 = {:g}, kappa0 = {:g} (residual {:.1e} of 1 + w)'.format(
                         a_t0, kappa0, steps[-1] / scale))
    ef = fit(e_nodes)
    _, Rf = update(ef)
    x = np.asarray(x, dtype='f8')
    v = state(x, ef)
    u, mh = v['u'], v['mh']
    L = u * Rf(x)
    m = u * mh
    a = np.exp(x)
    return dict(x=x, a_t0=a_t0, kappa0=kappa0, wplus=v['e'], rho_de=v['r'], E2=v['E2'], u=u, S=v['S'], T=v['T'], alpha_M=m, alpha_B=-m,
                Q=mh**2 * u / (2. * a_t0), L=L, Fm1=np.expm1(L), kstar=kappa0 * a * np.sqrt(v['E2']) * _H0_OVER_H,
                Omega_cb=sp.Omega_cb * a**-3 / v['E2'], Omega_phi0=Ophi0, steps=steps, residual=steps[-1] / scale)


def tables(model):
    """mochi_class' inputs from :func:`solve`'s output: ``(dict(x, Delta_M2, D_kin, cs2, rho_de), alpha_B today)``."""
    return dict(x=model['x'], Delta_M2=model['Fm1'], D_kin=model['Q'], cs2=np.ones_like(model['Q']), rho_de=model['rho_de']), float(model['alpha_B'][-1])


def eft_finite_coefficients(model, eta):
    r"""
    The quasi-static source at :math:`\eta = \ln a`, from :func:`solve`'s output: ``dict(h1, D0, N3, N5)`` with
    :math:`\mu = h_1 (D_0 + N_5 k^2) / (D_0 + N_3 k^2)`, :math:`h_1 = 1 / M_\ast^2`, :math:`D_0 = k_\star^2` in
    :math:`(h/{\rm Mpc})^2`, :math:`N_3 = 1`, :math:`N_5 = 1 + \alpha_t` (the keys of
    ``cosmoprimo.mochiclassy.Background._eft_finite_coefficients``, up to the common factor
    :math:`c_s^2 D_{\rm kin}` of :math:`D_0`, :math:`N_3`, :math:`N_5`, which :math:`\mu` does not see). Before the
    table (:math:`\ln a < -5`) the force is off.
    """
    from scipy.interpolate import CubicSpline
    eta = np.asarray(eta, dtype='f8')
    xm = model['x']
    inside = np.clip(eta, xm[0], xm[-1])
    early = eta < xm[0]
    T = np.where(early, 0., np.exp(CubicSpline(xm, np.log(model['T']))(inside)))
    h1 = np.where(early, 1., np.exp(-CubicSpline(xm, model['L'])(inside)))
    # k_star = kappa0 aH is defined at any time (the background before the table is LCDM to 1e-9 of rho_crit)
    kstar = np.exp(CubicSpline(xm, np.log(model['kstar']), extrapolate=True)(eta))
    return dict(h1=h1, D0=kstar**2, N3=np.ones_like(eta), N5=1. + T, noslip=False)


def eft_interpolators(a_t0, kappa0, eta=None, xnow=XNOW, extrapolate=True, **cosmo):
    """fkptjax's four splines (``eftde_h1_interp``, ``eftde_d0_interp``, ``eftde_n3_interp``, ``eftde_n5_interp``) for
    one model with concrete parameters: the keys of ``mochiclassy.Background.eft_interpolators()``, without a
    Boltzmann run. Default grid: 512 points on ``[xnow - 0.2, 0]``."""
    from scipy.interpolate import CubicSpline
    if eta is None:
        eta = np.linspace(xnow - 0.2, 0., 512)
    eta = np.unique(np.asarray(eta, dtype='f8').ravel())
    values = eft_finite_coefficients(solve(a_t0, kappa0, **cosmo), eta)
    names = {'h1': 'eftde_h1_interp', 'D0': 'eftde_d0_interp', 'N3': 'eftde_n3_interp', 'N5': 'eftde_n5_interp'}
    return {key: CubicSpline(eta, values[name], extrapolate=extrapolate) for name, key in names.items()}


def de_interpolators(model, eta=None, xnow=XNOW):
    r"""The scalar's density as fkptjax takes a dark energy that is not CPL, from :func:`solve`'s output:
    ``dict(de_eta_grid, de_lnrho_grid, de_w_grid)``, :math:`\ln[\rho_\phi(a) / \rho_\phi(1)]` and :math:`w_\phi(a)` on
    ``eta`` (default: 512 points on ``[xnow - 0.2, 0]``), the keys of ``mochiclassy.Background.de_interpolators()``."""
    from scipy.interpolate import CubicSpline
    if eta is None:
        eta = np.linspace(xnow - 0.2, 0., 512)
    eta = np.asarray(eta, dtype='f8').ravel()
    xm = model['x']
    inside = np.clip(eta, xm[0], xm[-1])
    return {'de_eta_grid': eta, 'de_lnrho_grid': CubicSpline(xm, np.log(model['rho_de']))(inside), 'de_w_grid': CubicSpline(xm, model['wplus'])(inside) - 1.}


def fkpt_interpolators(a_t0, kappa0, eta=None, xnow=XNOW, extrapolate=True, **cosmo):
    """Everything fkptjax takes from the model, from one solve: the four splines of :func:`eft_interpolators` and the
    dark-energy table of :func:`de_interpolators`."""
    from scipy.interpolate import CubicSpline
    model = solve(a_t0, kappa0, **cosmo)
    grid = np.linspace(xnow - 0.2, 0., 512) if eta is None else np.unique(np.asarray(eta, dtype='f8').ravel())
    values = eft_finite_coefficients(model, grid)
    names = {'h1': 'eftde_h1_interp', 'D0': 'eftde_d0_interp', 'N3': 'eftde_n3_interp', 'N5': 'eftde_n5_interp'}
    out = {key: CubicSpline(grid, values[name], extrapolate=extrapolate) for name, key in names.items()}
    out.update(de_interpolators(model, eta=grid))
    return out


def growth(k, z, a_t0=None, kappa0=None, model=None, sp=None, x0=np.log(1e-3), **cosmo):
    r"""
    Quasi-static linear growth of cold matter, :math:`D'' + (2 + H'/H) D' = \tfrac32 \Omega_{cb}(a) \mu(k, a) D`
    (neutrinos not clustering), for the model against GR on :math:`\Lambda`\ CDM with the same densities today.

    Returns ``(D / D_GR, f / f_GR)`` of shape ``(len(k), len(z))`` (cosmoprimo's layout), ``k`` in :math:`h`/Mpc.
    Give ``a_t0`` and ``kappa0`` (and the cosmology), or ``model``, the output of :func:`solve`, with ``sp``.
    """
    from scipy.integrate import solve_ivp
    from scipy.interpolate import CubicSpline
    if sp is None:
        sp = species(**cosmo)
    if model is None:
        model = solve(a_t0, kappa0, sp=sp)
    k = np.atleast_1d(np.asarray(k, dtype='f8'))
    Ophi0 = 1. - sp.rho0()
    xm = model['x']
    splines = {name: CubicSpline(xm, np.log(model[name])) for name in ('E2', 'T', 'kstar')}
    splines.update({name: CubicSpline(xm, model[name]) for name in ('S', 'L')})

    def rhs(s, y, modified):
        a = np.exp(s)
        rho_o, p_o, _ = sp(np.array([s]))
        if not modified or s < xm[0]:
            E2 = float(rho_o[0]) + Ophi0
            S, mu = float(rho_o[0] + p_o[0]) / E2, 1.
        else:
            E2, S = float(np.exp(splines['E2'](s))), float(splines['S'](s))
            ks = float(np.exp(splines['kstar'](s)))
            mu = (1. + float(np.exp(splines['T'](s))) * k**2 / (k**2 + ks**2)) * np.exp(-float(splines['L'](s)))
        D, dD = y[:k.size], y[k.size:]
        return np.concatenate([dD, -(2. - 1.5 * S) * dD + 1.5 * sp.Omega_cb * a**-3 / E2 * mu * D])

    xs = -np.log1p(np.atleast_1d(np.asarray(z, dtype='f8')))
    order = np.argsort(xs)
    inv = np.argsort(order)
    a0 = np.exp(x0)
    out = []
    for modified in (True, False):
        sol = solve_ivp(rhs, (x0, 0.), np.concatenate([np.full(k.size, a0), np.full(k.size, a0)]), t_eval=xs[order],
                        args=(modified,), rtol=1e-9, atol=1e-13, method='DOP853')
        out.append((sol.y[:k.size].T[inv].T, (sol.y[k.size:] / sol.y[:k.size]).T[inv].T))
    return out[0][0] / out[1][0], out[0][1] / out[1][1]

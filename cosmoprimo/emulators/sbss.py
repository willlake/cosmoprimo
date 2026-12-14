r"""
Softly Broken Shift Symmetric (SBSS) gravity without a Boltzmann code, in jax.

mochi_class' ``gravity_model = sbss`` (arXiv:2611.07035) solves the scalar field with the background and
shoots on its amplitude so that the dark energy closes the budget today. This module solves the same
background from the paper's dynamical system, with the same shooting, in a form that traces under
``jax.jit`` and ``jax.vmap``:

- :func:`stable`: ``True`` where mochi_class would run the model (a history exists, no ghost, no gradient
  instability), plus the pole-scale criterion of the pipeline's quasi-static one-loop source. It is the gate
  of the emulators' node sets and of the sampling prior.
- :func:`eft_finite_coefficients`, :func:`eft_interpolators`: the quasi-static source of fkptjax's kernels,
  :math:`\mu(k, a) = h_1 (D_0 + N_5 k^2) / (D_0 + N_3 k^2)`, the twin of
  ``cosmoprimo.emulators.mochiclass.eft_interpolators`` for the parametrised models.
- :func:`de_interpolators`: the dark energy of the background as fkptjax's table
  (``de_eta_grid``, ``de_lnrho_grid``, ``de_w_grid``), the twin of ``mochiclassy.Background.de_interpolators``.
- :func:`solve`: the history itself, and the symmetry breaking :math:`u` the model has when
  :math:`\Omega_{\rm de} = 10^{-3}` (:math:`u_\star`, :math:`t_{u\star}`), next to its input;
  :func:`tu_of_tu_star` inverts that map.

The model. :math:`L = R/2 + K - G_3 \Box\phi`, :math:`K = c_k e^{-\lambda_k \phi} X^n`,
:math:`G_3 = c_g e^{-\lambda_g \phi} X^m`, :math:`m = (2n - 1)/6`, :math:`r = \lambda_k / \lambda_g`;
:math:`\alpha_T = \alpha_M = 0`, :math:`M_\ast^2 = 1`. Variables (eq. 3.13 of the paper), :math:`N = \ln a`:

.. math:: x_k = \frac{K}{3H^2},\quad x_g = \alpha_B,\quad u = \frac{d\ln V_g}{dN},\quad x_H = \frac{d\ln H^2}{dN}.

Inputs: ``n``, ``r``, ``tu`` (:math:`u_{\rm ref} = 10^{-7} \sinh t_u`, the value of :math:`u` extrapolated
to :math:`\Omega_{\rm de} = 10^{-3}` along the scaling of the radiation era: mochi_class' input) and the
initial braiding fraction :math:`f = x_g / \Omega_{\rm de}`, given as ``f_ini`` or through ``tf``
(:math:`f = 2n + t_f\,[6n / (4n + 1) - 2n]`, :math:`0 < t_f < 1` the healthy window); by default the value
with :math:`c_s^2 = 1` in the radiation era. The initial conditions sit on the radiation-era scaling solution
at :math:`a = 10^{-9}` (:data:`A_INI`), as in mochi_class.

What is solved: the three equations for :math:`\ln(-x_k)`, :math:`\ln x_g`, :math:`\ln|u|` (eq. 3.15-3.17),
by a fixed-step fourth-order Runge-Kutta scheme on :func:`default_grid` (1024 steps), and the amplitude
:math:`\ln \Omega_{\rm de}(a = 10^{-9})` by bisection then false position (Illinois), a fixed number of
histories each. Massive neutrinos are exact (the Fermi-Dirac integrals of
``cosmoprimo.emulators.mochiclass``). Validation against mochi_class: ``SBSSGravity/check_sbss_jax.py``.

Supported range: :math:`0 < n \leq 0.4` (beyond, the amplitude at :math:`a = 10^{-9}` leaves double
precision; mochi_class refuses those models as well).
"""

import functools

import numpy as np
import jax
from jax import numpy as jnp
from jax import lax

from cosmoprimo.jax import use_jax
from .mochiclass import (omega_g, _ncdm_integrals, T_NCDM_DEFAULT, QS_A_MIN, QS_K_POLE_MAX, XNOW, EFT_FINITE_KEYS,
                         _H0_OVER_H, _k_B_, _eV_, _IRHO_0, _IP_0, _ZETA3_FACTOR,
                         _NCDM_Y, _NCDM_LOGY, _NCDM_LOGRHO, _NCDM_LOGP, _NCDM_DP)

__all__ = ['stable', 'scan', 'solve', 'eft_finite_coefficients', 'eft_interpolators', 'de_interpolators', 'fkpt_interpolators',
           'tu_of_tu_star', 'u_ref_of_tu', 'tu_of_u', 'f_window', 'f_baseline', 'f_of_tf', 'default_grid',
           'A_INI', 'OMEGA_REF', 'QS_K_POLE_MAX', 'QS_A_MIN', 'XNOW']

#: Scale factor of the initial conditions (mochi_class' start for this model, the paper's a_ini).
A_INI = 1e-9

#: Dark energy fraction at which ``u_ref`` is quoted.
OMEGA_REF = 1e-3

#: The amplitude is searched below this value of ln Omega_de(A_INI), as in mochi_class.
LN_AMP_MAX = float(np.log(1e-2))

# The pole-scale criterion (``qs_pole=True``) uses ``cosmoprimo.emulators.mochiclass.QS_K_POLE_MAX``, 1e-2 h/Mpc
# for every model since 2026-12-13. For this model: on the matter-era scaling solution the pole of the
# quasi-static source sits at k = sqrt(27/2) a H for every n, r and t_u, i.e. at 9.1 to 9.5e-3 sqrt(Omega_m)
# h/Mpc at z = 60, with a strength (N5 - N3) / N5 of 1e-3 at most there. fkptjax evaluates mu at k = 0.1 h/Mpc
# for it (its scale dependence over 0.01 <= k <= 0.3 is below 2e-3 against a tolerance of 3e-2), so the pole
# is never met (``SBSSGravity/check_pole_threshold.py``).

#: Largest |Omega_de(a = 1) - (1 - Omega_M)| for which the shooting counts as converged.
RESIDUAL_MAX = 1e-6

#: Steps of the integration grid before and after ``A_SPLIT`` (uniform in ln a on each side).
N_EARLY, N_LATE, A_SPLIT = 192, 832, 1e-3

#: Histories of the shooting. The bracket is mochi_class' (``gravity_models_sbss_estimate_smg``): from the
#: amplitude of the scaling solutions continued to today, steps that double, upwards to :data:`LN_AMP_MAX`
#: (or downwards) until the dark energy fraction today passes its target, so that the same root is found
#: where there are several. Its ``len(BRACKET_STEPS)`` histories are solved together; the bracket is then
#: halved ``N_BISECT`` times and refined by ``N_FALSI`` false-position (Illinois) steps.
BRACKET_STEPS = np.array([-31., -15., -7., -3., -1., 0., 1., 3., 7., 15., 31., 63., 127., 255., 511.])
N_BISECT, N_FALSI = 8, 12

_COSMO_KEYS = ('h', 'omega_b', 'omega_cdm', 'm_ncdm', 'deg_ncdm', 'T_ncdm', 'N_ur', 'T_cmb', 'omega_ncdm')
_COSMO_DEFAULTS = dict(h=0.6736, omega_b=0.02237, omega_cdm=0.12, m_ncdm=0.06, deg_ncdm=1., T_ncdm=T_NCDM_DEFAULT,
                       N_ur=2.0328, T_cmb=2.7255, omega_ncdm=None)
#: the cosmological inputs that are arrays (the others are constants of the background, plain numbers)
_COSMO_ARRAYS = ('h', 'omega_b', 'omega_cdm', 'm_ncdm', 'N_ur')

#: Models solved together when the inputs are concrete arrays (memory: about 60 kB a model).
CHUNK = 2048


# --------------------------------------------------------------------------------------
# the model's own constants
# --------------------------------------------------------------------------------------
def u_ref_of_tu(tu):
    """``u = 1e-7 sinh(t_u)``, the sampling variable of arXiv:2611.07035 (its eq. C.2)."""
    return 1e-7 * (jnp.sinh(tu) if use_jax(tu) else np.sinh(tu))


def tu_of_u(u):
    """Inverse of :func:`u_ref_of_tu`."""
    return jnp.arcsinh(1e7 * u) if use_jax(u) else np.arcsinh(1e7 * np.asarray(u, dtype='f8'))


def f_window(n):
    """Healthy window of the braiding fraction in the radiation era: gradient instability below ``2n``,
    ghost above ``6n / (4n + 1)``."""
    return 2. * n, 6. * n / (4. * n + 1.)


def f_baseline(n):
    """Braiding fraction with ``c_s^2 = 1`` in the radiation era: the baseline of arXiv:2611.07035."""
    return 6. * n * (1. - n) / (2. + n - 4. * n**2)


def f_of_tf(n, tf):
    """Braiding fraction at the position ``tf`` (0 to 1) of its healthy window."""
    lo, hi = f_window(n)
    return lo + tf * (hi - lo)


def default_grid(n_early=N_EARLY, n_late=N_LATE, a_split=A_SPLIT):
    """The integration grid in ln a: ``n_early`` uniform steps from :data:`A_INI` to ``a_split`` (the scaling
    solutions: smooth), then ``n_late`` to today."""
    return np.concatenate([np.linspace(np.log(A_INI), np.log(a_split), n_early + 1)[:-1], np.linspace(np.log(a_split), 0., n_late + 1)])


# --------------------------------------------------------------------------------------
# what is not dark energy
# --------------------------------------------------------------------------------------
def _matter_constants(h, omega_b, omega_cdm, m_ncdm, N_ur, omega_ncdm, deg_ncdm, T_ncdm, T_cmb):
    """(Omega_r, Omega_m, ncdm prefactor, ncdm mass over temperature): CLASS' conventions, as
    ``cosmoprimo.emulators.mochiclass.background``."""
    h2 = h**2
    Om_g = omega_g(T_cmb) / h2
    Om_r = Om_g * (1. + N_ur * 7. / 8. * (4. / 11.)**(4. / 3.))
    Om_m = (omega_b + omega_cdm) / h2
    M = m_ncdm / _k_B_ * _eV_ / T_ncdm / T_cmb
    pref = 15. / np.pi**4 * deg_ncdm * T_ncdm**4 * Om_g
    if omega_ncdm is not None:
        pref = pref * (omega_ncdm / h2) / (pref * _ncdm_integrals(M)[0])
    return Om_r, Om_m, pref, M


_NCDM_LOGY0, _NCDM_DLOGY, _NCDM_NY = float(_NCDM_LOGY[0]), float(_NCDM_LOGY[1] - _NCDM_LOGY[0]), int(_NCDM_LOGY.size)


def _ncdm(y):
    """The Fermi-Dirac integrals Irho(y), Ip(y) and y dIp/dy of ``cosmoprimo.emulators.mochiclass._ncdm_integrals``,
    the same tables and the same linear interpolation in ln y, with the node found by arithmetic (the table is
    uniform in ln y) instead of a search: ``jnp.interp`` inside the integration loop does not compile for a GPU
    (jax 0.10.2: "Failed to evaluate instruction (min)", 2026-12-13), and this is faster on a CPU as well."""
    ly = jnp.log(jnp.clip(y, 1e-300, None))
    x = jnp.clip((ly - _NCDM_LOGY0) / _NCDM_DLOGY, 0., _NCDM_NY - 1.)
    i = jnp.clip(jnp.floor(x).astype(jnp.int32), 0, _NCDM_NY - 2)
    t = x - i

    def lerp(table):
        table = jnp.asarray(table)
        return table[i] * (1. - t) + table[i + 1] * t

    lo, hi = y < _NCDM_Y[0], y > _NCDM_Y[-1]
    irho = jnp.where(lo, _IRHO_0, jnp.where(hi, _ZETA3_FACTOR * y, jnp.exp(lerp(_NCDM_LOGRHO))))
    ip = jnp.where(lo, _IP_0, jnp.where(hi, 0., jnp.exp(lerp(_NCDM_LOGP))))
    ydip = jnp.where(lo | hi, 0., y * lerp(_NCDM_DP))
    return irho, ip, ydip


def _matter(N, mc):
    """rho / rho_crit0, p / rho and d(p / rho) / dN of radiation, matter and massive neutrinos at N = ln a."""
    Om_r, Om_m, pref, M = mc
    am4 = jnp.exp(-4. * N)
    rho_r = Om_r * am4
    irho, ip, ydip = _ncdm(jnp.exp(N) * M)
    rho_n, p_n = pref * am4 * irho, pref * am4 * ip
    rho = rho_r + Om_m * jnp.exp(-3. * N) + rho_n
    p = rho_r / 3. + p_n
    dp = -4. * rho_r / 3. - 4. * p_n + pref * am4 * ydip
    wM = p / rho
    return rho, wM, dp / rho + 3. * wM * (1. + wM)


# --------------------------------------------------------------------------------------
# the dynamical system
# --------------------------------------------------------------------------------------
def _algebra(xk, xg, u, wM, n, r):
    """Every algebraic relation at one point (eq. 3.15-3.21 of the paper; ``wM`` is p / rho of what is not
    dark energy, which generalises the paper's Omega_r / 3 to massive neutrinos)."""
    m = (2. * n - 1.) / 6.
    Ode = (2. * n - 1.) * xk + xg * (1. - u / (6. * m))
    PM = (1. - Ode) * wM
    aK = 6. * n * (2. * n - 1.) * xk + xg * (6. * m - (1. + m) / m * u)
    alpha = aK + 1.5 * xg**2
    rhs = (xk * (6. * n - (1. - 2. * n) * r * u) + 1.5 * xg * (1. - xk - PM + xg * u / (6. * m))
           - xg * u * ((1. - m) / m + u / (6. * m)))
    xphi = -rhs / alpha
    wOde = xk - xg * (xphi + u / (6. * m))
    xH = -3. * (1. + wOde + PM)
    dlnxk = 6. * n * xphi - xH + r * u
    dlnxg = 3. * xphi * (1. + 2. * m) - 0.5 * xH + u
    dlnu = 3. * xphi - 0.5 * xH
    # alpha c_s^2 (eq. 3.21, the Bellini-Sawicki expression), written so that nothing of order one cancels
    # while Omega_de << 1
    acs2 = xg + 3. * (Ode + wOde) - 0.5 * xg * (xg - xH) + xg * dlnxg
    return dict(Omega_de=Ode, wOde=wOde, alpha_K=aK, alpha=alpha, x_H=xH, dlnxk=dlnxk, dlnxg=dlnxg, dlnu=dlnu, alpha_cs2=acs2)


def _state(y, sgn):
    return -jnp.exp(y[0]), jnp.exp(y[1]), sgn * jnp.exp(y[2])


def _initial(lnA, n, u_ref, f):
    """The radiation-era scaling solution at A_INI, where Omega_de = exp(lnA): ln(-x_k), ln x_g, ln|u| and
    the sign of u (0 for the shift-symmetric model)."""
    m = (2. * n - 1.) / 6.
    s = (5. - 4. * n) / (2. * (2. - n))
    nonzero = u_ref != 0.
    ln_u = jnp.where(nonzero, jnp.log(jnp.where(nonzero, jnp.abs(u_ref), 1.)) + s * (lnA - np.log(OMEGA_REF)), 0.)
    sgn = jnp.sign(u_ref)
    u = sgn * jnp.exp(ln_u)
    y = jnp.stack([lnA + jnp.log((1. - f * (1. - u / (6. * m))) / (1. - 2. * n)), lnA + jnp.log(f), ln_u])
    return y, sgn


def _rhs(N, y, sgn, n, r, mc):
    xk, xg, u = _state(y, sgn)
    al = _algebra(xk, xg, u, _matter(N, mc)[1], n, r)
    dy = jnp.stack([al['dlnxk'], al['dlnxg'], al['dlnu']])
    # a singular history (ghost: alpha -> 0, or no room left for matter) is abandoned, as in mochi_class
    ok = (al['alpha'] > 0.) & (al['Omega_de'] > 0.) & (al['Omega_de'] < 1.) & jnp.all(jnp.isfinite(dy))
    return dy, ok


def _integrate(lnA, n, r, u_ref, f, mc, grid, stack=False):
    """Fourth-order Runge-Kutta from A_INI to today on ``grid``. Returns the last state, whether the history
    could be followed, the sign of u and, with ``stack``, the state at every node."""
    y0, sgn = _initial(lnA, n, u_ref, f)

    def step(carry, x):
        y, alive = carry
        N, h = x
        k1, o1 = _rhs(N, y, sgn, n, r, mc)
        k2, o2 = _rhs(N + 0.5 * h, y + 0.5 * h * k1, sgn, n, r, mc)
        k3, o3 = _rhs(N + 0.5 * h, y + 0.5 * h * k2, sgn, n, r, mc)
        k4, o4 = _rhs(N + h, y + h * k3, sgn, n, r, mc)
        new = y + h / 6. * (k1 + 2. * k2 + 2. * k3 + k4)
        alive = alive & o1 & o2 & o3 & o4 & jnp.all(jnp.isfinite(new))
        y = jnp.where(alive, new, y)
        return (y, alive), (y if stack else None)

    (y, alive), ys = lax.scan(step, (y0, jnp.asarray(True)), (grid[:-1], grid[1:] - grid[:-1]))
    if stack:
        ys = jnp.concatenate([y0[None, :], ys], axis=0)
    return y, alive, sgn, ys


def _omega_de_today(lnA, n, r, u_ref, f, mc, grid):
    y, alive, sgn, _ = _integrate(lnA, n, r, u_ref, f, mc, grid)
    xk, xg, u = _state(y, sgn)
    Ode = _algebra(xk, xg, u, _matter(0., mc)[1], n, r)['Omega_de']
    return Ode, alive & jnp.isfinite(Ode)


def _shoot(n, r, u_ref, f, mc, grid):
    """ln Omega_de(A_INI) for which the dark energy closes the budget today. A history that cannot be
    followed counts as too much dark energy, as in mochi_class."""
    Om_r, Om_m, pref, M = mc
    target = 1. - _matter(0., mc)[0]
    feasible = target > 0.
    target_safe = jnp.where(feasible, target, 0.5)
    # the scaling solutions of the matter and radiation eras continued to today: a first guess
    a_eq = (Om_r + pref * _IRHO_0) / Om_m
    g_r, g_m = 2. * (2. - n) / (1. - 2. * n), 3. * (2. - n) / (2. * (1. - 2. * n))
    guess = jnp.log(target_safe) + g_m * jnp.log(a_eq) + g_r * jnp.log(A_INI / a_eq)

    def F(lnA):
        Ode, alive = _omega_de_today(lnA, n, r, u_ref, f, mc, grid)
        return jnp.where(alive, Ode - target_safe, 1.)

    # the bracket, with steps that double from the guess (mochi_class' rule): upwards while there is too
    # little dark energy today, downwards otherwise
    points = jnp.minimum(jnp.minimum(guess, LN_AMP_MAX - 1.) + BRACKET_STEPS, LN_AMP_MAX)
    values = jax.vmap(F)(points)
    i0 = int(np.flatnonzero(BRACKET_STEPS == 0.)[0])
    index = jnp.arange(points.shape[0])
    up = (index > i0) & (values >= 0.)
    i_up = jnp.argmax(up)
    down = ((index < i0) & (values < 0.))[:i0][::-1]
    i_down = i0 - 1 - jnp.argmax(down)
    upward = values[i0] < 0.
    i_lo = jnp.where(upward, i_up - 1, i_down)
    lo, hi, flo, fhi = points[i_lo], points[i_lo + 1], values[i_lo], values[i_lo + 1]
    bracketed = jnp.where(upward, jnp.any(up), jnp.any(down))

    def bisect(carry, _):
        lo, flo, hi, fhi = carry
        mid = 0.5 * (lo + hi)
        fm = F(mid)
        neg = fm < 0.
        return (jnp.where(neg, mid, lo), jnp.where(neg, fm, flo), jnp.where(neg, hi, mid), jnp.where(neg, fhi, fm)), None

    (lo, flo, hi, fhi), _ = lax.scan(bisect, (lo, flo, hi, fhi), None, length=N_BISECT)

    def falsi(carry, _):
        # Illinois: the end kept twice running has its value halved
        lo, flo, hi, fhi, side, _ = carry
        denom = fhi - flo
        c = jnp.clip((lo * fhi - hi * flo) / jnp.where(denom != 0., denom, 1.), lo, hi)
        fc = F(c)
        neg = fc < 0.
        flo2 = jnp.where(neg, fc, jnp.where(side == -1, 0.5 * flo, flo))
        fhi2 = jnp.where(neg, jnp.where(side == 1, 0.5 * fhi, fhi), fc)
        return (jnp.where(neg, c, lo), flo2, jnp.where(neg, hi, c), fhi2, jnp.where(neg, 1, -1), c), None

    (lo, flo, hi, fhi, side, lnA), _ = lax.scan(falsi, (lo, flo, hi, fhi, jnp.asarray(0), 0.5 * (lo + hi)), None, length=N_FALSI)
    return lnA, feasible & bracketed, target, guess


def _node(N, y, sgn, n, r, mc):
    """Every output at one point of a history."""
    xk, xg, u = _state(y, sgn)
    rho, wM, dwM = _matter(N, mc)
    al = _algebra(xk, xg, u, wM, n, r)
    # d x_H / dN along the solution, exactly: the algebra differentiated with the flow as tangent
    tangents = (xk * al['dlnxk'], xg * al['dlnxg'], u * al['dlnu'], dwM)
    _, dxH = jax.jvp(lambda *args: _algebra(*args, n, r)['x_H'], (xk, xg, u, wM), tangents)
    Ode, xH, N3 = al['Omega_de'], al['x_H'], al['alpha_cs2']
    E2 = rho / (1. - Ode)
    aH = jnp.exp(N) * jnp.sqrt(E2) * _H0_OVER_H
    wtot = -1. - xH / 3.
    # the quasi-static mass, eq. 62-69 of arXiv:1902.06978 with alpha_M = alpha_T = 0 (alpha_1 = alpha_B):
    # mu^2 = -(3/2) (x_g x_H)' - (9/2) x_H [x_g + (1 + w) Omega_de] - (9/4) x_g x_H^2
    mu2 = 4.5 * xg * (-dxH / 3. + wtot * xH) - 1.5 * xH * (N3 - xg + 0.5 * xg**2)
    positive = N3 > 0.
    kp = aH * jnp.sqrt(jnp.maximum(-mu2, 0.) / jnp.where(positive, N3, 1.))
    kp = jnp.where(positive, kp, jnp.inf)
    kp = jnp.where(mu2 >= 0., 0., kp)
    kp = jnp.where(N >= np.log(QS_A_MIN), kp, 0.)
    return dict(Omega_de=Ode, w=al['wOde'] / Ode, x_k=xk, x_g=xg, u=u, alpha_K=al['alpha_K'], alpha=al['alpha'],
                alpha_cs2=N3, cs2=N3 / al['alpha'], x_H=xH, E2=E2, aH=aH, mu2=mu2, D0=aH**2 * mu2, N3=N3, N5=N3 + 0.5 * xg**2,
                k_pole=kp, ln_rho_de=jnp.log(Ode * E2))


def _hermite(grid, ys, dys, N):
    """Cubic Hermite interpolation of the states at N (scalar or array), from the nodes and their derivatives."""
    i = jnp.clip(jnp.searchsorted(grid, N, side='right', method='compare_all') - 1, 0, grid.shape[0] - 2)       # no loop: see _ncdm
    h = grid[i + 1] - grid[i]
    t = ((N - grid[i]) / h)[..., None]
    h = h[..., None]
    return ((2. * t**3 - 3. * t**2 + 1.) * ys[i] + (t**3 - 2. * t**2 + t) * h * dys[i]
            + (-2. * t**3 + 3. * t**2) * ys[i + 1] + (t**3 - t**2) * h * dys[i + 1])


def _solve_one(n, r, u_ref, f, h, omega_b, omega_cdm, m_ncdm, N_ur, omega_ncdm, eta, grid, deg_ncdm, T_ncdm, T_cmb):
    """One model: the amplitude, the history at the grid nodes, the summary the gate needs, the pivot and,
    with ``eta``, the outputs there."""
    mc = _matter_constants(h, omega_b, omega_cdm, m_ncdm, N_ur, omega_ncdm, deg_ncdm, T_ncdm, T_cmb)
    lnA, bracketed, target, guess = _shoot(n, r, u_ref, f, mc, grid)
    _, alive, sgn, ys = _integrate(lnA, n, r, u_ref, f, mc, grid, stack=True)
    dys = jax.vmap(lambda N, y: _rhs(N, y, sgn, n, r, mc)[0])(grid, ys)
    nodes = jax.vmap(lambda N, y: _node(N, y, sgn, n, r, mc))(grid, ys)
    residual = nodes['Omega_de'][-1] - target
    history = bracketed & alive & (jnp.abs(residual) < RESIDUAL_MAX)

    # u when Omega_de first reaches OMEGA_REF: the crossing bracketed on the nodes, then refined on the
    # interpolated states
    yr = jnp.log(jnp.where(nodes['Omega_de'] > 0., nodes['Omega_de'], 1.) / OMEGA_REF)
    cross = (yr[:-1] < 0.) & (yr[1:] >= 0.)
    i = jnp.argmax(cross)
    slope = (yr[i + 1] - yr[i]) / (grid[i + 1] - grid[i])
    N_star = grid[i] - yr[i] / slope

    def refine(N_star, _):
        y = _hermite(grid, ys, dys, N_star)
        xk, xg, u = _state(y, sgn)
        Ode = _algebra(xk, xg, u, _matter(N_star, mc)[1], n, r)['Omega_de']
        return jnp.clip(N_star - jnp.log(Ode / OMEGA_REF) / slope, grid[i], grid[i + 1]), None

    N_star, _ = lax.scan(refine, N_star, None, length=4)
    has_star = jnp.any(cross) & history
    u_star = jnp.where(has_star, sgn * jnp.exp(_hermite(grid, ys, dys, N_star)[2]), jnp.nan)
    out = dict(history=history, ln_amplitude=lnA, ln_amplitude_guess=guess, residual=residual,
               min_alpha=jnp.min(nodes['alpha']), min_alpha_cs2=jnp.min(nodes['alpha_cs2']), max_alpha_B=jnp.max(nodes['x_g']),
               k_pole_max=jnp.max(nodes['k_pole']), Omega_de0=nodes['Omega_de'][-1], w0=nodes['w'][-1],
               u_ref=u_ref, tu=jnp.arcsinh(1e7 * u_ref), f_ini=f, u_star=u_star, tu_star=jnp.arcsinh(1e7 * u_star),
               z_star=jnp.where(has_star, jnp.expm1(-N_star), jnp.nan))
    if eta is not None:
        at = jax.vmap(lambda N, y: _node(N, y, sgn, n, r, mc))(eta, _hermite(grid, ys, dys, eta))
        at['ln_rho_de'] = at['ln_rho_de'] - nodes['ln_rho_de'][-1]
        out.update(at)
    return out


@functools.lru_cache(maxsize=None)
def _compiled(with_eta, with_omega_ncdm, deg_ncdm, T_ncdm, T_cmb):
    """The solver of a batch of models, compiled once per configuration."""
    grid = jnp.asarray(default_grid())

    def one(n, r, u_ref, f, h, omega_b, omega_cdm, m_ncdm, N_ur, omega_ncdm, eta):
        return _solve_one(n, r, u_ref, f, h, omega_b, omega_cdm, m_ncdm, N_ur, omega_ncdm if with_omega_ncdm else None,
                          eta if with_eta else None, grid, deg_ncdm, T_ncdm, T_cmb)

    return jax.jit(jax.vmap(one, in_axes=(0,) * 10 + (None,)))


def _run(n, r, tu, tf=None, f_ini=None, eta=None, chunk=CHUNK, **cosmo):
    """Broadcast the inputs, solve, and give the outputs the broadcast shape (plus eta's)."""
    bad = set(cosmo) - set(_COSMO_KEYS)
    if bad:
        raise TypeError('unexpected argument(s) {}; expected one of {}'.format(sorted(bad), list(_COSMO_KEYS)))
    if tf is not None and f_ini is not None:
        raise ValueError('give tf or f_ini, not both')
    cosmo = {**_COSMO_DEFAULTS, **cosmo}
    static = tuple(float(cosmo[name]) for name in ('deg_ncdm', 'T_ncdm', 'T_cmb'))
    with_omega_ncdm = cosmo['omega_ncdm'] is not None
    f = f_ini if f_ini is not None else (f_baseline(n) if tf is None else f_of_tf(n, tf))
    args = [n, r, u_ref_of_tu(tu), f] + [cosmo[name] for name in _COSMO_ARRAYS] + [cosmo['omega_ncdm'] if with_omega_ncdm else 0.]
    traced = use_jax(*args, tracer_only=True)
    if eta is not None:
        eta = np.asarray(eta, dtype='f8')
        eta_shape, eta = eta.shape, jnp.asarray(eta.ravel())
    if traced:
        args = jnp.broadcast_arrays(*(jnp.asarray(arg, dtype='f8') for arg in args))
        shape = args[0].shape
        grid = jnp.asarray(default_grid())
        fun = lambda *a: _solve_one(*a[:9], a[9] if with_omega_ncdm else None, eta, grid, *static)   # noqa: E731
        for _ in shape:
            fun = jax.vmap(fun)
        out = fun(*args)
    else:
        args = np.broadcast_arrays(*(np.asarray(arg, dtype='f8') for arg in args))
        shape = args[0].shape
        args = [arg.ravel() for arg in args]
        fun = _compiled(eta is not None, with_omega_ncdm, *static)
        dummy = jnp.zeros(1) if eta is None else eta
        size = args[0].size
        pieces = []
        for start in range(0, size, chunk):
            sl = slice(start, min(start + chunk, size))
            pieces.append({name: np.asarray(value) for name, value in fun(*(jnp.asarray(arg[sl]) for arg in args), dummy).items()})
        out = {name: np.concatenate([piece[name] for piece in pieces], axis=0) for name in pieces[0]} if pieces else {}
        out = {name: value.reshape(shape + value.shape[1:]) for name, value in out.items()}
    if eta is not None:
        out = {name: value.reshape(value.shape[:-1] + eta_shape) if value.ndim > len(shape) else value for name, value in out.items()}
    return out


# --------------------------------------------------------------------------------------
# public interface
# --------------------------------------------------------------------------------------
def scan(n, r, tu, tf=None, f_ini=None, **cosmo):
    r"""
    What the gate needs of each model: ``history`` (the shooting found an amplitude and the history could be
    followed to today), ``min_alpha`` (:math:`\alpha = \alpha_K + \tfrac{3}{2} \alpha_B^2`, the kinetic term),
    ``min_alpha_cs2`` (:math:`\alpha c_s^2`), ``max_alpha_B``, ``k_pole_max`` (h/Mpc, over ``a >= QS_A_MIN``),
    and ``Omega_de0``, ``w0``, ``ln_amplitude``, ``residual``, ``u_ref``, ``tu``, ``f_ini``, ``u_star``,
    ``tu_star``, ``z_star``.

    All of ``n``, ``r``, ``tu``, ``tf`` / ``f_ini`` and the cosmology (``h``, ``omega_b``, ``omega_cdm``,
    ``m_ncdm``, ``N_ur``; ``omega_ncdm``) broadcast; ``deg_ncdm``, ``T_ncdm``, ``T_cmb`` are plain numbers.
    Concrete inputs are solved in chunks by a compiled function and returned as numpy arrays; traced inputs
    (inside ``jax.jit`` / ``vmap``) are traced.
    """
    return _run(n, r, tu, tf=tf, f_ini=f_ini, **cosmo)


def stable(n, r, tu, tf=None, f_ini=None, qs_pole=False, qs_pole_kmax=None, **cosmo):
    r"""
    ``True`` where mochi_class would run the SBSS model, ``False`` where it would abort:

    - an amplitude closes the budget today and the history can be followed (``history``);
    - no ghost, :math:`\alpha > 0`, and no gradient instability, :math:`\alpha c_s^2 \geq 0`, from
      :math:`a = 10^{-9}` to today;
    - :math:`\alpha_B` stays below 2;
    - the inputs are in range: :math:`0 < n < 1/2` and the initial braiding fraction strictly inside its
      healthy window.

    ``qs_pole`` adds the pipeline's pole-scale criterion, ``k_pole_max < qs_pole_kmax``
    (``cosmoprimo.emulators.mochiclass.QS_K_POLE_MAX`` = 1e-2 h/Mpc when ``None``), which is not one of mochi_class' own.
    """
    s = scan(n, r, tu, tf=tf, f_ini=f_ini, **cosmo)
    xnp = jnp if use_jax(*s.values(), tracer_only=True) else np
    lo, hi = f_window(n)
    ok = s['history'] & (s['min_alpha'] > 0.) & (s['min_alpha_cs2'] >= 0.) & (s['max_alpha_B'] < 2.)
    ok = ok & (xnp.asarray(n) > 0.) & (xnp.asarray(n) < 0.5) & (s['f_ini'] > lo) & (s['f_ini'] < hi)
    if qs_pole:
        ok = ok & (s['k_pole_max'] < (QS_K_POLE_MAX if qs_pole_kmax is None else qs_pole_kmax))
    return ok


def solve(n, r, tu, eta=None, tf=None, f_ini=None, **cosmo):
    r"""
    The history at :math:`\eta = \ln a` (default: 512 points on ``[XNOW - 0.2, 0]``): everything of
    :func:`scan`, plus arrays over ``eta``: ``Omega_de``, ``w``, ``x_k``, ``x_g`` (:math:`\alpha_B`), ``u``,
    ``alpha_K``, ``alpha``, ``cs2``, ``x_H``, ``E2`` (:math:`H^2 / H_0^2`), ``aH`` (h/Mpc), ``mu2``, ``D0``
    (:math:`(h/{\rm Mpc})^2`), ``N3``, ``N5``, ``k_pole`` and ``ln_rho_de``
    (:math:`\ln[\rho_{\rm de}(a) / \rho_{\rm de}(1)]`). ``eta`` is a fixed (numpy) grid inside
    :math:`[\ln 10^{-9}, 0]`.
    """
    if eta is None:
        eta = np.linspace(XNOW - 0.2, 0., 512)
    return _run(n, r, tu, tf=tf, f_ini=f_ini, eta=eta, **cosmo)


def eft_finite_coefficients(n, r, tu, eta, tf=None, f_ini=None, **cosmo):
    r"""
    The finite coefficients of the quasi-static source at :math:`\eta = \ln a`, with the keys of
    ``cosmoprimo.emulators.mochiclass.eft_finite_coefficients``:

    .. math:: h_1 = 1,\quad D_0 = a^2 H^2 \mu^2,\quad N_3 = \alpha c_s^2,\quad N_5 = N_3 + x_g^2 / 2,

    so that :math:`\mu(k \to \infty) = N_5 / N_3 = 1 + \alpha_B^2 / (2 \alpha c_s^2)`. Also ``history``
    (``False``: the coefficients are meaningless), ``k_pole_max``, ``mu2``, ``aH``, ``alpha_1``.
    """
    s = _run(n, r, tu, tf=tf, f_ini=f_ini, eta=eta, **cosmo)
    xnp = jnp if use_jax(*s.values(), tracer_only=True) else np
    return {'h1': xnp.ones_like(s['N3']), 'D0': s['D0'], 'N3': s['N3'], 'N5': s['N5'], 'alpha_1': s['x_g'], 'mu2': s['mu2'],
            'aH': s['aH'], 'cs2num': s['N3'], 'noslip': False, 'history': s['history'], 'k_pole_max': s['k_pole_max']}


def _concrete(name, *values):
    if use_jax(*values, tracer_only=True):
        raise TypeError('{} builds arrays for one model and takes concrete parameters; under a trace use solve'.format(name))


def eft_interpolators(n, r, tu, eta=None, xnow=XNOW, extrapolate=True, tf=None, f_ini=None, **cosmo):
    """The quasi-static source as fkptjax's interpolators (scipy CubicSplines of eta; D0 in (h/Mpc)^2), for
    one model with concrete parameters: the keys of ``mochiclassy.Background.eft_interpolators()``."""
    from scipy.interpolate import CubicSpline
    from cosmoprimo.cosmology import CosmologyComputationError
    _concrete('eft_interpolators', n, r, tu, *cosmo.values())
    if eta is None:
        eta = np.linspace(xnow - 0.2, 0., 512)
    eta = np.unique(np.asarray(eta, dtype='f8').ravel())
    values = eft_finite_coefficients(n, r, tu, eta, tf=tf, f_ini=f_ini, **cosmo)
    if not bool(values['history']):
        raise CosmologyComputationError('SBSS: no viable history for n = {}, r = {}, t_u = {}'.format(n, r, tu))
    toret = {}
    for name, key in EFT_FINITE_KEYS.items():
        value = np.asarray(values[name], dtype='f8')
        if not np.all(np.isfinite(value)):
            raise CosmologyComputationError('SBSS: {}(eta) is not finite'.format(name))
        toret[key] = CubicSpline(eta, value, extrapolate=extrapolate)
    return toret


def de_interpolators(n, r, tu, eta=None, xnow=XNOW, tf=None, f_ini=None, **cosmo):
    """The dark energy of the background as fkptjax's table, for one model with concrete parameters:
    ``de_eta_grid``, ``de_lnrho_grid`` (ln of the density over its value today), ``de_w_grid``."""
    from cosmoprimo.cosmology import CosmologyComputationError
    _concrete('de_interpolators', n, r, tu, *cosmo.values())
    if eta is None:
        eta = np.linspace(xnow - 0.2, 0., 512)
    eta = np.unique(np.asarray(eta, dtype='f8').ravel())
    s = _run(n, r, tu, tf=tf, f_ini=f_ini, eta=eta, **cosmo)
    if not bool(s['history']):
        raise CosmologyComputationError('SBSS: no viable history for n = {}, r = {}, t_u = {}'.format(n, r, tu))
    return {'de_eta_grid': eta, 'de_lnrho_grid': np.asarray(s['ln_rho_de'], dtype='f8'), 'de_w_grid': np.asarray(s['w'], dtype='f8')}


def fkpt_interpolators(n, r, tu, eta=None, xnow=XNOW, extrapolate=True, tf=None, f_ini=None, **cosmo):
    """Everything fkptjax takes of this model, from one solution: the four splines of :func:`eft_interpolators`
    and the three arrays of :func:`de_interpolators`. One model, concrete parameters."""
    from scipy.interpolate import CubicSpline
    from cosmoprimo.cosmology import CosmologyComputationError
    _concrete('fkpt_interpolators', n, r, tu, *cosmo.values())
    if eta is None:
        eta = np.linspace(xnow - 0.2, 0., 512)
    eta = np.unique(np.asarray(eta, dtype='f8').ravel())
    s = _run(n, r, tu, tf=tf, f_ini=f_ini, eta=eta, **cosmo)
    values = {'h1': np.ones_like(s['N3']), 'D0': s['D0'], 'N3': s['N3'], 'N5': s['N5'], 'ln_rho_de': s['ln_rho_de'], 'w': s['w']}
    if not bool(s['history']) or not all(np.all(np.isfinite(value)) for value in values.values()):
        raise CosmologyComputationError('SBSS: no viable history for n = {}, r = {}, t_u = {}'.format(n, r, tu))
    toret = {key: CubicSpline(eta, np.asarray(values[name], dtype='f8'), extrapolate=extrapolate) for name, key in EFT_FINITE_KEYS.items()}
    toret.update(de_eta_grid=eta, de_lnrho_grid=np.asarray(values['ln_rho_de'], dtype='f8'), de_w_grid=np.asarray(values['w'], dtype='f8'))
    return toret


def tu_of_tu_star(n, r, tu_star, tf=None, f_ini=None, niter=6, **cosmo):
    r"""
    The input ``tu`` for which the model has :math:`t_{u\star} = {\rm asinh}(10^7 u_\star)` equal to ``tu_star``
    when :math:`\Omega_{\rm de} = 10^{-3}`: ``niter`` secant steps on ``tu``, each a full solution, started
    from ``tu = tu_star`` and ``tu_star + 0.3`` (the two differ by a factor 0.6 to 1 in u, no constant offset).
    NaN where a step has no history, which can refuse a model within 0.3 of the edge of the viable region
    (r > 0; for r <= 0 every t_u up to 13.6 has a history, n >= 1/8). Returns ``(tu, residual)``; traces like
    :func:`scan`.
    """
    xnp = jnp if use_jax(n, r, tu_star, tf, f_ini, *cosmo.values(), tracer_only=True) else np
    tu_star = xnp.asarray(tu_star, dtype='f8')

    def g(tu):
        return scan(n, r, tu, tf=tf, f_ini=f_ini, **cosmo)['tu_star'] - tu_star

    g0 = g(tu_star)
    t0 = tu_star + 0. * g0        # the broadcast shape
    t1 = t0 + 0.3
    g1 = g(t1)
    for _ in range(niter):
        denom = g1 - g0
        t2 = t1 - g1 * (t1 - t0) / xnp.where(denom != 0., denom, 1.)
        t2 = xnp.where(denom != 0., t2, t1)
        t0, g0 = t1, g1
        t1, g1 = t2, g(t2)
    return t1, g1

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
- :func:`growth_scales`: the linear growth factor and rate of the quasi-static source, the expansion rate and the
  comoving distance at a redshift, from one solution: what the emulators of the one-loop spectra divide their scalars by.
- :func:`distance_ratio`, :func:`acoustic_angle`, :func:`solve_acoustic_angle`: the comoving distance of the model
  relative to LCDM with the same matter and radiation, the acoustic angle that follows, and the ``h`` that gives an
  angle. For the emulators of the CMB, whose nodes are laid out in that angle (``cosmoprimo.emulators.cosmology``,
  option ``expansion``).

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
           'distance_ratio', 'acoustic_angle', 'solve_acoustic_angle', 'growth_scales',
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
#: The same refinement with the histories solved together (2026-12-18): ``SHOOT_ROUNDS`` rounds of ``SHOOT_TRIALS``
#: histories evenly spaced inside the bracket, each round cutting it by ``SHOOT_TRIALS + 1``, then ``SHOOT_FALSI``
#: false-position steps. The root is the same (to 1e-11 in the amplitude's log), found with 5 integrations in a
#: row in place of 20: on a GPU the time of a solve is its number of sequential steps, whatever the batch (0.84 s
#: for 22 integrations of 1024 steps on an A100), so this is what a chain wants there; on a CPU it is ten times the
#: work. Which one: :func:`shoot_mode`.
SHOOT_TRIALS, SHOOT_ROUNDS, SHOOT_FALSI = 63, 3, 2


def shoot_mode():
    """How the shooting refines its bracket: ``('sequential',)`` or ``('parallel', trials, rounds, falsi steps)``.
    ``COSMOPRIMO_SBSS_SHOOT`` in the environment: ``sequential``, ``parallel`` or ``parallel:TRIALS:ROUNDS:FALSI``;
    unset, parallel on a GPU and sequential elsewhere."""
    import os
    value = os.environ.get('COSMOPRIMO_SBSS_SHOOT', '').strip().lower()
    if not value:
        value = 'parallel' if jax.default_backend() in ('gpu', 'cuda') else 'sequential'
    if value == 'sequential':
        return ('sequential',)
    name, *numbers = value.split(':')
    if name != 'parallel' or len(numbers) not in (0, 3):
        raise ValueError('COSMOPRIMO_SBSS_SHOOT: sequential, parallel or parallel:TRIALS:ROUNDS:FALSI, not {!r}'.format(value))
    return ('parallel',) + (tuple(int(number) for number in numbers) if numbers else (SHOOT_TRIALS, SHOOT_ROUNDS, SHOOT_FALSI))

_COSMO_KEYS = ('h', 'omega_b', 'omega_cdm', 'm_ncdm', 'deg_ncdm', 'T_ncdm', 'N_ur', 'T_cmb', 'omega_ncdm')
_COSMO_DEFAULTS = dict(h=0.6736, omega_b=0.02237, omega_cdm=0.12, m_ncdm=0.06, deg_ncdm=1., T_ncdm=T_NCDM_DEFAULT,
                       N_ur=2.0328, T_cmb=2.7255, omega_ncdm=None)
#: the cosmological inputs that are arrays (the others are constants of the background, plain numbers)
_COSMO_ARRAYS = ('h', 'omega_b', 'omega_cdm', 'm_ncdm', 'N_ur')

#: Models solved together when the inputs are concrete arrays (memory: about 60 kB a model).
CHUNK = 2048

#: Intervals (even) of the Simpson rule of :func:`distance_ratio`, uniform in ln a from the redshift asked for to today.
N_DISTANCE = 512

#: Half steps of the growth integration of :func:`growth_scales`, uniform in ln a from z = 1090 to today (fourth-order
#: Runge-Kutta over pairs of them), and the wavenumber (h/Mpc) at which the quasi-static source is read by default: the
#: scale fkptjax integrates it at.
N_GROWTH, Z_GROWTH_INI, K_GROWTH = 640, 1090., 0.1

#: The batch sizes :func:`acoustic_angle` pads concrete inputs to (the solver is compiled once for each batch size).
ANGLE_CHUNKS = (1, 16, 128, 512, CHUNK)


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


def grid_size():
    """``(steps before A_SPLIT, steps after)`` of the integration grid: ``(N_EARLY, N_LATE)``, or
    ``COSMOPRIMO_SBSS_GRID=EARLY:LATE`` in the environment. The default grid is converged to 4e-10 (the growth and
    distance scales against a grid twice as fine, 1e-10 the acoustic angle); ``96:416`` is within 6e-9 of it and
    ``64:256`` within 5e-8 (2e-9 and 2e-8 the angle) over the region of the emulators, at half and a third of the
    sequential steps: for a chain on a GPU, where an emulator's divisor has to be the training's to much better
    than the fit's accuracy and no more. Nodes are evaluated, and regions laid out, on the default."""
    import os
    value = os.environ.get('COSMOPRIMO_SBSS_GRID', '').strip()
    if not value:
        return (N_EARLY, N_LATE)
    try:
        early, late = (int(number) for number in value.split(':'))
    except ValueError:
        raise ValueError('COSMOPRIMO_SBSS_GRID: EARLY:LATE (two numbers of steps), not {!r}'.format(value)) from None
    if early < 8 or late < 8:
        raise ValueError('COSMOPRIMO_SBSS_GRID: at least 8 steps on each side, not {!r}'.format(value))
    return (early, late)


def default_grid(n_early=None, n_late=None, a_split=A_SPLIT):
    """The integration grid in ln a: ``n_early`` uniform steps from :data:`A_INI` to ``a_split`` (the scaling
    solutions: smooth), then ``n_late`` to today."""
    early, late = grid_size()
    n_early, n_late = (early if n_early is None else n_early), (late if n_late is None else n_late)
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


def _shoot(n, r, u_ref, f, mc, grid, mode=('sequential',)):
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

    def together(carry, _):
        # every trial of a round at once; the bracket kept is the first change of sign from below, which is the one
        # the halvings reach when the bracket holds a single root
        lo, flo, hi, fhi = carry
        trials = lo + (hi - lo) * jnp.arange(1, mode[1] + 1) / (mode[1] + 1.)
        values = jax.vmap(F)(trials)
        points_all = jnp.concatenate([lo[None], trials, hi[None]])
        values_all = jnp.concatenate([flo[None], values, fhi[None]])
        j = jnp.argmax(values_all[1:] >= 0.)       # the first trial (or the upper end) that is not below the target
        return (points_all[j], values_all[j], points_all[j + 1], values_all[j + 1]), None

    if mode[0] == 'parallel':
        (lo, flo, hi, fhi), _ = lax.scan(together, (lo, flo, hi, fhi), None, length=mode[2])
        n_falsi = mode[3]
    else:
        (lo, flo, hi, fhi), _ = lax.scan(bisect, (lo, flo, hi, fhi), None, length=N_BISECT)
        n_falsi = N_FALSI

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

    (lo, flo, hi, fhi, side, lnA), _ = lax.scan(falsi, (lo, flo, hi, fhi, jnp.asarray(0), 0.5 * (lo + hi)), None, length=n_falsi)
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


def _solve_one(n, r, u_ref, f, h, omega_b, omega_cdm, m_ncdm, N_ur, omega_ncdm, eta, grid, deg_ncdm, T_ncdm, T_cmb,
               zq=None, nquad=0, zgrowth=None, kgrowth=K_GROWTH, shoot=('sequential',)):
    """One model: the amplitude, the history at the grid nodes, the summary the gate needs, the pivot and,
    with ``eta``, the outputs there; with ``zq`` (and ``nquad`` intervals), the comoving distance to that redshift;
    with ``zgrowth`` (a number), the growth of the quasi-static source at ``kgrowth`` and the expansion rate there."""
    mc = _matter_constants(h, omega_b, omega_cdm, m_ncdm, N_ur, omega_ncdm, deg_ncdm, T_ncdm, T_cmb)
    lnA, bracketed, target, guess = _shoot(n, r, u_ref, f, mc, grid, mode=shoot)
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
    if zq is not None:
        # int_0^z dz' / E(z') = int e^{-N} / E dN, Simpson over nquad intervals uniform in N from -ln(1 + z) to 0, for the model
        # and for LCDM with the same matter and radiation (everything that is not the scalar, plus a constant that closes the
        # budget today): the two integrands differ at late times only, so the ratio carries no quadrature error to speak of
        Nq = -jnp.log1p(zq) * (1. - jnp.linspace(0., 1., nquad + 1))
        at = jax.vmap(lambda N, y: _node(N, y, sgn, n, r, mc))(Nq, _hermite(grid, ys, dys, Nq))
        rest = at['E2'] * (1. - at['Omega_de'])
        weights = jnp.asarray(np.array([1.] + [4., 2.] * (nquad // 2 - 1) + [4., 1.]) / 3.) * (jnp.log1p(zq) / nquad)
        distance = jnp.sum(weights * jnp.exp(-Nq) / jnp.sqrt(at['E2']))
        distance_lcdm = jnp.sum(weights * jnp.exp(-Nq) / jnp.sqrt(rest + (1. - rest[-1])))
        out.update(distance=distance, distance_lcdm=distance_lcdm, distance_ratio=distance_lcdm / distance)
    if zgrowth is not None:
        # D'' + (2 + x_H / 2) D' = (3/2) Omega_cb(a) mu(k, a) D in N = ln a, mu = (D0 + N5 k^2) / (D0 + N3 k^2) the
        # quasi-static source (h1 = 1), from z = Z_GROWTH_INI on the growing mode of matter and radiation,
        # D = a + (2/3) a_eq: what fkptjax integrates for this model, and to 1e-5 what the linear spectrum of the
        # Boltzmann code grows by at the scales of the data (DESI-DR2-MG SBSSGravity, the linear pilot)
        Ng = jnp.linspace(-np.log1p(Z_GROWTH_INI), 0., N_GROWTH + 1)
        at = jax.vmap(lambda N, y: _node(N, y, sgn, n, r, mc))(Ng, _hermite(grid, ys, dys, Ng))
        mu = (at['D0'] + at['N5'] * kgrowth**2) / (at['D0'] + at['N3'] * kgrowth**2)
        source = 1.5 * mc[1] * jnp.exp(-3. * Ng) / at['E2'] * mu
        friction = 2. + 0.5 * at['x_H']
        Om_g = omega_g(T_cmb) / h**2
        a_eq = Om_g * (1. + 0.2271 * (N_ur + 1.0132 * deg_ncdm)) / (mc[1] + deg_ncdm * m_ncdm / 93.14 / h**2)
        a_ini = np.exp(-np.log1p(Z_GROWTH_INI))
        dN = Ng[2] - Ng[0]

        def rhs(y, i):
            return jnp.stack([y[1], -friction[i] * y[1] + source[i] * y[0]])

        def step(y, i):
            k1 = rhs(y, i)
            k2 = rhs(y + 0.5 * dN * k1, i + 1)
            k3 = rhs(y + 0.5 * dN * k2, i + 1)
            k4 = rhs(y + dN * k3, i + 2)
            y = y + dN / 6. * (k1 + 2. * k2 + 2. * k3 + k4)
            return y, y

        y0 = jnp.stack([a_ini + 2. / 3. * a_eq, a_ini + 0. * a_eq])
        _, steps = lax.scan(step, y0, jnp.arange(0, N_GROWTH, 2))
        D = jnp.concatenate([y0[:1], steps[:, 0]])
        dD = jnp.concatenate([y0[1:], steps[:, 1]])
        ddD = -friction[::2] * dD + source[::2] * D
        # cubic Hermite at the redshift asked for, of D with its derivative and of D' with its own
        Nz = -np.log1p(zgrowth)
        i = int(np.clip(np.searchsorted(np.linspace(-np.log1p(Z_GROWTH_INI), 0., N_GROWTH // 2 + 1), Nz, side='right') - 1, 0, N_GROWTH // 2 - 1))
        N0 = -np.log1p(Z_GROWTH_INI) + i * (np.log1p(Z_GROWTH_INI) / (N_GROWTH // 2))
        t = (Nz - N0) / dN

        def hermite(v0, d0, v1, d1):
            return ((2. * t**3 - 3. * t**2 + 1.) * v0 + (t**3 - 2. * t**2 + t) * dN * d0
                    + (-2. * t**3 + 3. * t**2) * v1 + (t**3 - t**2) * dN * d1)

        Dz = hermite(D[i], dD[i], D[i + 1], dD[i + 1])
        dDz = hermite(dD[i], ddD[i], dD[i + 1], ddD[i + 1])
        Ez2 = _node(Nz, _hermite(grid, ys, dys, Nz), sgn, n, r, mc)['E2']
        out.update(growth_D=Dz, growth_f=dDz / Dz, growth_D0=D[-1], E_z=jnp.sqrt(Ez2), mu_z=jnp.interp(Nz, Ng, mu))
    return out


@functools.lru_cache(maxsize=None)
def _compiled(with_eta, with_omega_ncdm, deg_ncdm, T_ncdm, T_cmb, nquad=0, zgrowth=None, kgrowth=K_GROWTH, shoot=('sequential',),
              size=(N_EARLY, N_LATE)):
    """The solver of a batch of models, compiled once per configuration (``nquad``: with the distance to a redshift;
    ``zgrowth``: with the growth at that redshift)."""
    grid = jnp.asarray(default_grid(*size))

    def one(n, r, u_ref, f, h, omega_b, omega_cdm, m_ncdm, N_ur, omega_ncdm, zq, eta):
        return _solve_one(n, r, u_ref, f, h, omega_b, omega_cdm, m_ncdm, N_ur, omega_ncdm if with_omega_ncdm else None,
                          eta if with_eta else None, grid, deg_ncdm, T_ncdm, T_cmb, zq=zq if nquad else None, nquad=nquad,
                          zgrowth=zgrowth, kgrowth=kgrowth, shoot=shoot)

    return jax.jit(jax.vmap(one, in_axes=(0,) * 11 + (None,)))


def _run(n, r, tu, tf=None, f_ini=None, eta=None, chunk=CHUNK, z=None, nquad=N_DISTANCE, zgrowth=None, kgrowth=K_GROWTH, **cosmo):
    """Broadcast the inputs, solve, and give the outputs the broadcast shape (plus eta's). ``z`` (it broadcasts with the
    inputs): also the distance to that redshift. ``zgrowth`` (one number): also the growth there."""
    bad = set(cosmo) - set(_COSMO_KEYS)
    if bad:
        raise TypeError('unexpected argument(s) {}; expected one of {}'.format(sorted(bad), list(_COSMO_KEYS)))
    if tf is not None and f_ini is not None:
        raise ValueError('give tf or f_ini, not both')
    cosmo = {**_COSMO_DEFAULTS, **cosmo}
    static = tuple(float(cosmo[name]) for name in ('deg_ncdm', 'T_ncdm', 'T_cmb'))
    with_omega_ncdm = cosmo['omega_ncdm'] is not None
    f = f_ini if f_ini is not None else (f_baseline(n) if tf is None else f_of_tf(n, tf))
    nquad = 0 if z is None else int(nquad)
    zgrowth, kgrowth = (None if zgrowth is None else float(zgrowth)), float(kgrowth)
    if zgrowth is not None and not 0. <= zgrowth < Z_GROWTH_INI:
        raise ValueError('the growth is integrated from z = {:g}: zgrowth = {:g}'.format(Z_GROWTH_INI, zgrowth))
    if nquad % 2:
        raise ValueError('nquad must be even (Simpson)')
    args = [n, r, u_ref_of_tu(tu), f] + [cosmo[name] for name in _COSMO_ARRAYS] + [cosmo['omega_ncdm'] if with_omega_ncdm else 0.]
    args.append(0. if z is None else z)
    traced = use_jax(*args, tracer_only=True)
    shoot = shoot_mode()
    if eta is not None:
        eta = np.asarray(eta, dtype='f8')
        eta_shape, eta = eta.shape, jnp.asarray(eta.ravel())
    if traced:
        args = jnp.broadcast_arrays(*(jnp.asarray(arg, dtype='f8') for arg in args))
        shape = args[0].shape
        grid = jnp.asarray(default_grid())
        fun = lambda *a: _solve_one(*a[:9], a[9] if with_omega_ncdm else None, eta, grid, *static,   # noqa: E731
                                    zq=a[10] if nquad else None, nquad=nquad, zgrowth=zgrowth, kgrowth=kgrowth, shoot=shoot)
        for _ in shape:
            fun = jax.vmap(fun)
        out = fun(*args)
    else:
        args = np.broadcast_arrays(*(np.asarray(arg, dtype='f8') for arg in args))
        shape = args[0].shape
        args = [arg.ravel() for arg in args]
        fun = _compiled(eta is not None, with_omega_ncdm, *static, nquad, zgrowth, kgrowth, shoot, grid_size())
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


def stable(n, r, tu, tf=None, f_ini=None, qs_pole=False, qs_pole_kmax=None, w0_max=None, early_max=None, z_early=10., **cosmo):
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

    ``w0_max`` and ``early_max`` add a cut that is no stability criterion either: the equation of state today below
    ``w0_max`` and the dark energy fraction at redshift ``z_early`` below ``early_max``. For r < 0 the (r, t_u) plane holds a
    plateau, a rise and a step into histories with early dark energy; an emulator is built on the first two, and the
    cut is then its node mask and the prior of the chains that read it (w0 < -0.5 and Omega_de(z = 10) < 0.01 keep
    72.5% of r in [-10, 0], t_u in [0, 13] at n = 1/4).
    """
    if early_max is None:
        s = scan(n, r, tu, tf=tf, f_ini=f_ini, **cosmo)
    else:
        s = _run(n, r, tu, tf=tf, f_ini=f_ini, eta=np.array([-np.log1p(float(z_early))]), **cosmo)
    xnp = jnp if use_jax(*s.values(), tracer_only=True) else np
    lo, hi = f_window(n)
    ok = s['history'] & (s['min_alpha'] > 0.) & (s['min_alpha_cs2'] >= 0.) & (s['max_alpha_B'] < 2.)
    ok = ok & (xnp.asarray(n) > 0.) & (xnp.asarray(n) < 0.5) & (s['f_ini'] > lo) & (s['f_ini'] < hi)
    if qs_pole:
        ok = ok & (s['k_pole_max'] < (QS_K_POLE_MAX if qs_pole_kmax is None else qs_pole_kmax))
    if w0_max is not None:
        ok = ok & (s['w0'] < w0_max)
    if early_max is not None:
        ok = ok & (s['Omega_de'][..., 0] < early_max)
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


# --------------------------------------------------------------------------------------
# distances and the acoustic angle
# --------------------------------------------------------------------------------------
def distance_ratio(n, r, tu, z, eta=None, tf=None, f_ini=None, nquad=N_DISTANCE, **cosmo):
    r"""
    The comoving distance to redshift ``z`` (which broadcasts with the model's inputs), from the same solution as
    :func:`scan`: everything of :func:`scan` (and of :func:`solve` with ``eta``), plus ``distance``
    (:math:`\int_0^z dz' / E(z')`, in units of :math:`c / H_0`), ``distance_lcdm``, the same for LCDM with the model's
    matter and radiation (flat: a constant closes the budget today), and ``distance_ratio`` =
    ``distance_lcdm / distance``. Simpson's rule over ``nquad`` intervals uniform in :math:`\ln a`; the two integrands
    share the grid and differ at late times only, so the ratio is the accurate quantity. NaN without a history.
    """
    return _run(n, r, tu, tf=tf, f_ini=f_ini, eta=eta, z=z, nquad=nquad, **cosmo)


def growth_scales(n, r, tu, z, k=K_GROWTH, tf=None, f_ini=None, **cosmo):
    r"""
    What the emulators of the one-loop spectra divide their scalars by, at redshift ``z`` (one number) and from one
    solution: everything of :func:`scan`, plus

    - ``growth_D``, ``growth_f``: the linear growth factor and rate :math:`d\ln D / d\ln a` of matter under the
      quasi-static source at wavenumber ``k`` (h/Mpc), :math:`\mu = (D_0 + N_5 k^2) / (D_0 + N_3 k^2)`,

      .. math:: D'' + (2 + x_H / 2)\, D' = \tfrac{3}{2}\, \Omega_{cb}(a)\, \mu(k, a)\, D,

      in :math:`\ln a`, started at z = 1090 on the growing mode of matter and radiation, :math:`D = a + \tfrac{2}{3} a_{\rm eq}`
      (so :math:`D \to a` in the matter era); ``growth_D0`` the same today; ``mu_z`` the source at ``z``;
    - ``E_z`` (:math:`H(z) / H_0`) and ``distance`` (:math:`\int_0^z dz' / E`, units of :math:`c / H_0`; with
      ``distance_lcdm`` and ``distance_ratio`` as :func:`distance_ratio`).

    The growth is the one fkptjax integrates for this model. The linear spectrum of mochi_class over its square is
    fitted to 1.2e-5 at the median and 5e-5 at worst over k 0.02 to 0.2 h/Mpc by a polynomial of the six parameters
    (8000 nodes, n = 1/4, inside the cut w0 < -0.5), where the spectrum itself is fitted to 8e-5 and 5e-3.
    Inputs as :func:`scan`; traces like it.
    """
    return _run(n, r, tu, tf=tf, f_ini=f_ini, z=float(z), zgrowth=float(z), kgrowth=float(k), **cosmo)


def _z_star(omega_b, omega_m):
    """The redshift of last scattering of Hu & Sugiyama (1996), as ``cosmoprimo.emulators.analytic.theta_analytic`` has it."""
    return 1048. * (1. + 0.00124 * omega_b ** -0.738) * (1. + (0.0783 * omega_b ** -0.238 / (1. + 39.5 * omega_b ** 0.763)) * omega_m ** (0.560 / (1. + 21.1 * omega_b ** 1.81)))


@functools.lru_cache(maxsize=None)
def _closed_form_angle(deg_ncdm, T_ncdm, T_cmb):
    """``theta_analytic`` of LCDM over arrays of (h, omega_b, omega_cdm, m_ncdm, N_ur), compiled."""
    from .analytic import theta_analytic
    species = np.ones(max(int(round(deg_ncdm)), 1))

    def one(h, omega_b, omega_cdm, m_ncdm, N_ur):
        return theta_analytic(h, omega_b, omega_cdm, w0=-1., wa=0., m_ncdm=m_ncdm * species, N_ur=N_ur, T_cmb=T_cmb, T_ncdm_over_cmb=T_ncdm)

    return one, jax.jit(jax.vmap(one))


def acoustic_angle(n, r, tu, eta=None, tf=None, f_ini=None, **cosmo):
    r"""
    The acoustic angle of the model in the closed form of ``cosmoprimo.emulators.analytic.theta_analytic``:

    .. math:: \theta = \theta^{\rm closed\ form}_{\Lambda{\rm CDM}}(h, \omega_b, \omega_{\rm cdm})\; \frac{D_M^{\Lambda{\rm CDM}}(z_\star)}{D_M(z_\star)},

    the closed form of LCDM at the same ``h`` and densities times :func:`distance_ratio` at the Hu & Sugiyama
    :math:`z_\star`: the sound horizon is the same (the scalar is negligible before recombination for a model an emulator
    is built on: :func:`stable` with ``early_max``), the distance is the model's. Against mochi_class' own
    ``theta_star`` it has the closed form's offset (2.5e-3 to 3.1e-3 over the box of the CMB emulators) to 2e-7
    (39 models, ``SBSSGravity/sbss_theta_check.py``), so a slab of the closed-form angle is a slab of the model's.

    Returns everything of :func:`distance_ratio` at :math:`z_\star`, plus ``theta`` (NaN without a history) and
    ``z_star_cmb``. Inputs as :func:`scan`; concrete arrays are solved in batches padded to :data:`ANGLE_CHUNKS`
    (one compilation a batch size), traced inputs are traced. ``omega_ncdm`` is not supported here.
    """
    cosmo = dict(cosmo)
    if cosmo.get('omega_ncdm', None) is not None:
        raise ValueError('acoustic_angle takes the neutrino masses (m_ncdm), not omega_ncdm')
    full = {**_COSMO_DEFAULTS, **cosmo}
    static = tuple(float(full[name]) for name in ('deg_ncdm', 'T_ncdm', 'T_cmb'))
    inputs = [n, r, tu] + ([] if tf is None else [tf]) + ([] if f_ini is None else [f_ini]) + [full[name] for name in _COSMO_ARRAYS]
    traced = use_jax(*inputs, tracer_only=True)
    xnp = jnp if traced else np
    inputs = xnp.broadcast_arrays(*(xnp.asarray(value, dtype='f8') for value in inputs))
    shape = inputs[0].shape
    one, batched = _closed_form_angle(*static)
    if traced:
        model, background = inputs[:len(inputs) - len(_COSMO_ARRAYS)], dict(zip(_COSMO_ARRAYS, inputs[-len(_COSMO_ARRAYS):]))
        closed = one
        for _ in shape:
            closed = jax.vmap(closed)
        closed = closed(*background.values())
        pad = 0
    else:
        # one compiled batch size: pad with the last model
        size = int(np.prod(shape, dtype=int))
        if not size:
            raise ValueError('acoustic_angle: no model given')
        chunk = next((value for value in ANGLE_CHUNKS if size <= value), ANGLE_CHUNKS[-1])
        pad = (-size) % chunk
        inputs = [np.concatenate([value.ravel(), np.repeat(value.ravel()[-1:], pad)]) for value in inputs]
        model, background = inputs[:len(inputs) - len(_COSMO_ARRAYS)], dict(zip(_COSMO_ARRAYS, inputs[-len(_COSMO_ARRAYS):]))
        closed = np.concatenate([np.asarray(batched(*(jnp.asarray(value[start:start + chunk]) for value in background.values())))
                                 for start in range(0, size + pad, chunk)])
    omega_m = background['omega_b'] + background['omega_cdm'] + static[0] * background['m_ncdm'] / 93.14
    z_star = _z_star(background['omega_b'], omega_m)
    names = ['n', 'r', 'tu'] + ([] if tf is None else ['tf']) + ([] if f_ini is None else ['f_ini'])
    out = _run(*model[:3], **dict(zip(names[3:], model[3:])), eta=eta, z=z_star, **background,
               **dict(zip(('deg_ncdm', 'T_ncdm', 'T_cmb'), static)), **({} if traced else {'chunk': chunk}))
    out = dict(out, theta=closed * out['distance_ratio'], z_star_cmb=z_star)
    if not traced:
        out = {name: value[:size].reshape(shape + value.shape[1:]) for name, value in out.items()}
    return out


def solve_acoustic_angle(theta, n, r, tu, limits=(0.4, 1.0), tol=5e-10, maxiter=24, tf=None, f_ini=None, **cosmo):
    r"""
    The ``h`` in ``limits`` at which :func:`acoustic_angle` is ``theta`` (the angle itself, not a hundred times it), for
    concrete arrays of models: the inverse of the map an emulator laid out in the angle needs, once a node.

    The angle grows with ``h`` at fixed densities. The Illinois method on ``theta(h) / theta - 1``, every model of the
    batch at each step (about ten solutions a model for ``tol`` = 5e-10, six for 1e-6); the lower end of the bracket is
    raised to where the matter leaves room for a dark energy (:math:`\Omega_m \leq 0.9`). NaN where the bracket does not
    hold the angle, where an end has no history, or where ``maxiter`` steps do not reach ``tol``. ``h`` is not among
    ``cosmo``. Returns ``(h, info)``, ``info`` the outputs of :func:`acoustic_angle` at the solution (NaN and False
    where there is none) with ``found``.
    """
    if 'h' in cosmo:
        raise ValueError('solve_acoustic_angle solves for h: do not give it')
    full = {**_COSMO_DEFAULTS, **cosmo}
    arrays = [theta, n, r, tu] + ([] if tf is None else [tf]) + ([] if f_ini is None else [f_ini]) \
        + [full[name] for name in _COSMO_ARRAYS if name != 'h']
    if use_jax(*arrays, tracer_only=True):
        raise TypeError('solve_acoustic_angle takes concrete parameters')
    arrays = [np.array(value, dtype='f8') for value in np.broadcast_arrays(*(np.asarray(value, dtype='f8') for value in arrays))]
    shape = arrays[0].shape
    arrays = [value.ravel() for value in arrays]
    theta, n, r, tu = arrays[:4]
    extra = {}
    index = 4
    for name, value in (('tf', tf), ('f_ini', f_ini)):
        if value is not None:
            extra[name] = arrays[index]
            index += 1
    background = dict(zip([name for name in _COSMO_ARRAYS if name != 'h'], arrays[index:]))
    static = {name: float(full[name]) for name in ('deg_ncdm', 'T_ncdm', 'T_cmb')}
    size = theta.size

    def angle(h, sel):
        out = acoustic_angle(n[sel], r[sel], tu[sel], h=h, **{name: value[sel] for name, value in extra.items()},
                             **{name: value[sel] for name, value in background.items()}, **static)
        return out

    def residual(h, sel):
        with np.errstate(all='ignore'):
            return np.asarray(angle(h, sel)['theta']) / theta[sel] - 1.

    omega_m = background['omega_b'] + background['omega_cdm'] + static['deg_ncdm'] * background['m_ncdm'] / 93.14
    every = np.arange(size)
    lo = np.maximum(float(limits[0]), np.sqrt(omega_m / 0.9))
    hi = np.full(size, float(limits[1]))
    h = np.full(size, np.nan)
    if size:
        glo, ghi = residual(lo, every), residual(hi, every)
        with np.errstate(invalid='ignore'):
            active = np.isfinite(glo) & np.isfinite(ghi) & (glo <= 0.) & (ghi >= 0.) & (lo < hi)
        side = np.zeros(size, dtype=int)
        for _ in range(int(maxiter)):
            sel = np.flatnonzero(active)
            if not sel.size:
                break
            x = (lo[sel] * ghi[sel] - hi[sel] * glo[sel]) / (ghi[sel] - glo[sel])
            g = residual(x, sel)
            bad = ~np.isfinite(g)
            done = np.abs(g) < tol
            h[sel[done]] = x[done]
            active[sel[done | bad]] = False
            go = ~done & ~bad
            up = g > 0.
            k = sel[go & up]
            hi[k], ghi[k] = x[go & up], g[go & up]
            glo[k] = np.where(side[k] == +1, 0.5 * glo[k], glo[k])
            side[k] = +1
            k = sel[go & ~up]
            lo[k], glo[k] = x[go & ~up], g[go & ~up]
            ghi[k] = np.where(side[k] == -1, 0.5 * ghi[k], ghi[k])
            side[k] = -1
    found = np.isfinite(h)
    info = {}
    if found.any():
        sel = np.flatnonzero(found)
        for name, value in angle(h[sel], sel).items():
            value = np.asarray(value)
            full_value = np.zeros((size,) + value.shape[1:], dtype=value.dtype) if value.dtype.kind == 'b' \
                else np.full((size,) + value.shape[1:], np.nan)
            full_value[sel] = value
            info[name] = full_value.reshape(shape + value.shape[1:])
    info['found'] = found.reshape(shape)
    return h.reshape(shape), info

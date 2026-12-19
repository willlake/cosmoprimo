r"""
No Slip gravity in its endpoint form, without a Boltzmann code, in jax.

The model (DESI-DR2-MG ``Parameterization/NoSlip_Endpoint_Model.md``; the one-constant form of 2026-12-17). On a
w0waCDM background, :math:`\alpha_B = -2 \alpha_M`, :math:`\alpha_T = 0`, constant :math:`\alpha_K`, and the
Planck-mass history :math:`u = \ln(M_\ast^2 / M_{\rm Pl}^2)` is solved from the scalar's gradient-stability condition,
not written down as a shape. With :math:`N = \ln a` and primes for :math:`d/dN`,

.. math::

    u' = \alpha_M, \qquad
    \alpha_M' = -\frac{H'}{H} \alpha_M + \frac{R}{2} (1 - e^{-u})
                + \frac{\Omega_{\rm DE}}{2} \left[3 (1 + w) - \alpha_K\right], \qquad
    u \to 0\ (a \to 0), \quad u(a = 1) = \ln M_{\ast,0}^2 ,

:math:`R = 3 (\rho + p)_{\rm matter + radiation} / H^2`, which gives, for every solution,

.. math:: (\alpha_K + 6 \alpha_M^2)\, c_s^2 = \alpha_K\, \Omega_{\rm DE} > 0 , \qquad
          c_s^2 = \frac{\alpha_K\, \Omega_{\rm DE}}{\alpha_K + 6 \alpha_M^2} \leq \Omega_{\rm DE} \leq 1 .

The same law on both sides of :math:`w = -1`: the sound speed is a smooth function of time, positive and never
superluminal, for any :math:`\alpha_K > 0`. Every :math:`(w_0, w_a)` is stable by construction: there is no
stability wall, and :func:`stable` only says whether mochi_class would run the model. The one sampled parameter is
``lnM2_0``, :math:`\ln(M_\ast^2 / M_{\rm Pl}^2)` today (negative: a smaller Planck mass, stronger gravity today;
:math:`G_{\rm eff} / G = e^{-{\rm lnM2\_0}}` on small scales). The one fixed constant is the kineticity ``alpha_K``
(:data:`ALPHA_K_DEFAULT`), which here also enters the Planck-mass history: in the source it is a shift of :math:`w`
by :math:`-\alpha_K / 3`. The model is GR exactly for :math:`w = -1 + \alpha_K / 3` and ``lnM2_0 = 0``; on any
other background the Planck mass runs, by an amount that grows with :math:`|3 (1 + w) - \alpha_K|\, \Omega_{\rm DE}`.

What is here, the twin of ``cosmoprimo.emulators.sbss`` for this model:

- :func:`solve`: the history at any :math:`\ln a`;
- :func:`growth`: the closed-form growth relative to GR, :math:`(D / D_{\rm GR}, f / f_{\rm GR})`: an emulator's divisor.
- :func:`alphas`: :math:`(\alpha_B, \alpha_M, \alpha_T, \alpha_B', M_\ast^2)` in the order of
  ``cosmoprimo.emulators.mochiclass.alphas_hill_valley``;
- :func:`alphas_table`: the table mochi_class takes as ``gravity_model = external_alphas``
  (``cosmoprimo.mochiclassy`` writes it for ``gravity_model = 'noslip_endpoint'``);
- :func:`eft_finite_coefficients`, :func:`eft_interpolators`: the quasi-static source of fkptjax's kernels.
  No slip has :math:`\mu = h_1 = 1 / M_\ast^2` at every :math:`k` (``N5`` is ``N3``);
- :func:`stable`.

How it is solved. In the radiation era the equation has a free mode :math:`a^{1 + \sqrt 3}` that vanishes at
early times with its derivative, so "GR early" leaves its amount open and :math:`u(1)` fixes it. Integrating
forward, that amount has to cancel what the driven response excites, which loses digits when
:math:`w_0 + w_a > -1/\sqrt 3`. So the equation is integrated BACKWARD from today, from
:math:`(u, \alpha_M) = ({\rm lnM2\_0}, s_0)`, and :math:`s_0` is found such that :math:`u = 0` at
:math:`a = 10^{-5}` (:data:`A_START`): backward, the wanted solution decays and the only other one,
:math:`a^{1 - \sqrt 3}`, grows by 3000, so the condition is well conditioned for every background and what
it neglects (the wanted solution's own value there, below :math:`10^{-9}`) changes :math:`u` today by less than
:math:`10^{-12}`. A fixed-step fourth-order Runge-Kutta scheme on :func:`default_grid`; :math:`s_0` first from the
linearised equation (:math:`1 - e^{-u} \to u`, where :math:`u(10^{-5})` is exactly linear in it), then a fixed
number of secant steps on the full one with :math:`u = 0` imposed at :math:`a = 0.1`, then :math:`10^{-2}`,
:math:`10^{-3}` and :math:`10^{-5}` (a trial history grows backward, so each stage starts close enough for the
next); :math:`u` is clipped at :data:`U_CLIP` inside the exponential so that a trial history stays finite, and a
history that reaches the clip counts as not found. It traces under ``jax.jit`` and ``jax.vmap``. Before
:data:`A_START` the functions are zero.

Validation against the adaptive solver of ``Parameterization/scripts/nse_branches.py`` (kind ``endlam`` with
``eps = alpha_K / 3``), against the collocation solver of ``Parameterization/NoSlip_Smooth_OmegaDE_Endpoint.md`` and
against mochi_class' own table: ``Parameterization/scripts/pipeline_check_cosmoprimo.py``.
"""

import functools

import numpy as np
import jax
from jax import numpy as jnp
from jax import lax

from cosmoprimo.jax import use_jax
from .mochiclass import background, T_NCDM_DEFAULT, QS_K_POLE_MAX, XNOW, EFT_FINITE_KEYS, _H0_OVER_H, _COSMO_KEYS

__all__ = ['stable', 'solve', 'growth', 'alphas', 'alphas_table', 'eft_finite_coefficients', 'eft_interpolators', 'default_grid', 'table_grid',
           'A_START', 'U_CLIP', 'ALPHA_B_MAX', 'ALPHA_K_DEFAULT', 'XNOW']

#: The (constant) kineticity, the model's one fixed constant: (alpha_K + 6 alpha_M^2) c_s^2 = alpha_K Omega_DE.
ALPHA_K_DEFAULT = 0.01
#: Scale factor where the backward integration ends and u = 0 is imposed; the functions are zero before it.
A_START = 1e-5
#: The solver's grid in ln a: N_EARLY uniform steps from A_START to N_SPLIT, N_LATE from N_SPLIT to today.
N_SPLIT = -5.5
N_EARLY, N_LATE = 256, 2200
#: The grid of :func:`stable` (n_early, n_late): the gate needs alpha_M today to a percent, not the history to 1e-9, and
#: runs inside a sampler's prior (12 times fewer steps: 0.5 ms a model on a CPU against 6).
GATE_GRID = (32, 160)
#: Secant steps on alpha_M today at each stage (u at the stage's scale factor is linear in it up to the term
#: 1 - exp(-u)), after the linear solution; the stages' scale factors, A_START being the last. Five: with three, 0.7% of
#: the production box, all of it never-phantom backgrounds with 1 + w above 1 where 1/M_*^2 - 1 reaches 0.4 to 2.4, ended
#: above MISS_MAX (9068 points, 2026-12-17); with five none does (|u(A_START)| <= 1.3e-11).
N_SECANT = 5
A_STAGES = (0.1, 1e-2, 1e-3)
#: The second value of alpha_M today a stage's secant starts from, relative to the best so far.
S_SEED = 1e-6
#: A history counts as found when |u| at A_START is below this (the search ends at 1e-12 or better).
MISS_MAX = 1e-8
#: mochi_class refuses a model whose braiding reaches 2 (2 - alpha_B is a denominator of its perturbation equations):
#: here alpha_B = -2 alpha_M is largest today, and reaches 2 at strongly negative lnM2_0. :func:`stable` keeps this
#: much away from it. 1.98 since 2026-12-17 (was 1.9): the spectra are smooth up to 1.995 on nine backgrounds (the
#: code refuses at 2.005), and the lower prior edge lnM2_0 = -0.45 has 1.958 at the worst corner of the production box.
ALPHA_B_MAX = 1.98
#: Where the closed-form growth (:func:`growth`) starts, with the model and GR equal: a = 1e-3. Later is not early
#: enough at the corner of the box where dark energy is a few percent of the density at recombination (started at
#: z = 244 the ratio is off by up to 3.4% there; 7499 points of the production box, 2026-12-17).
A_GROWTH = 1e-3
#: |u| is clipped at this value inside exp(-u), so that a trial history of the secant search, which grows by 3000
#: backward, stays finite; a history whose |u| reaches it is not a solution and counts as not found.
U_CLIP = 2.
#: The table handed to mochi_class: from 1e-14, 5e-4 in ln a after N_SPLIT (mochi_class asks <= 7.5e-4 on [-2, 0]).
TABLE_A_MIN, TABLE_N_EARLY, TABLE_DN = 1e-14, 400, 5e-4
CHUNK = 256

_COSMO_ARRAYS = ('h', 'omega_b', 'omega_cdm', 'w0', 'wa', 'm_ncdm', 'N_ur')
_COSMO_DEFAULTS = dict(h=0.6736, omega_b=0.02237, omega_cdm=0.12, w0=-1., wa=0., m_ncdm=0.06, deg_ncdm=1., T_ncdm=T_NCDM_DEFAULT,
                       N_ur=2.0328, T_cmb=2.7255, omega_ncdm=None, Omega_smg=None)


def default_grid(n_early=N_EARLY, n_late=N_LATE, a_start=A_START, n_split=N_SPLIT):
    """The solver's nodes in ln a, ascending, from ``a_start`` to today."""
    early = np.linspace(np.log(a_start), n_split, n_early, endpoint=False)
    return np.concatenate([early, np.linspace(n_split, 0., n_late + 1)])


def table_grid(a_min=TABLE_A_MIN, n_early=TABLE_N_EARLY, dn=TABLE_DN, n_split=N_SPLIT):
    """ln a of the table for mochi_class' ``external_alphas``."""
    early = np.linspace(np.log(a_min), n_split, n_early, endpoint=False)
    return np.concatenate([early, np.linspace(n_split, 0., int(round(-n_split / dn)) + 1)])


def _coefficients(lna, cosmo, derivs=False):
    """What the equation needs of the background at ln a: Omega_DE, R, w, H'/H (and, for the quasi-static source,
    the rest of ``mochiclass.background``)."""
    bg = background(jnp.exp(lna), derivs=derivs, **cosmo)
    out = dict(Ode=bg['Omega_de'], R=3. * bg['X_m'], w=bg['w'], xi=-1.5 * (bg['X_m'] + bg['X_de']))
    if derivs:
        out.update(X_m=bg['X_m'], X_de=bg['X_de'], dp=bg['dp_wo'] + bg['dp_de'], E2=bg['E2'])
    return out


def _rhs(u, s, c, alpha_K, linear=False):
    restoring = u if linear else -jnp.expm1(-jnp.clip(u, -U_CLIP, U_CLIP))
    return s, -c['xi'] * s + 0.5 * c['R'] * restoring + 0.5 * c['Ode'] * (3. * (1. + c['w']) - alpha_K)


def _backward(b, s0, alpha_K, cn, cm, h, stack=False, linear=False):
    """RK4 from today down the grid: ``cn`` the coefficients at the nodes (ascending), ``cm`` at the midpoints,
    ``h`` the (positive) steps. Returns (u, alpha_M) at the first node, or at every node (ascending) with ``stack``."""

    def step(carry, x):
        u, s = carry
        c1, c12, c0, dn = x          # at the upper node, the midpoint, the lower node
        dn = -dn
        k1u, k1s = _rhs(u, s, c1, alpha_K, linear=linear)
        k2u, k2s = _rhs(u + 0.5 * dn * k1u, s + 0.5 * dn * k1s, c12, alpha_K, linear=linear)
        k3u, k3s = _rhs(u + 0.5 * dn * k2u, s + 0.5 * dn * k2s, c12, alpha_K, linear=linear)
        k4u, k4s = _rhs(u + dn * k3u, s + dn * k3s, c0, alpha_K, linear=linear)
        new = (u + dn / 6. * (k1u + 2. * k2u + 2. * k3u + k4u), s + dn / 6. * (k1s + 2. * k2s + 2. * k3s + k4s))
        return new, (new if stack else None)

    upper = {name: value[1:][::-1] for name, value in cn.items()}
    lower = {name: value[:-1][::-1] for name, value in cn.items()}
    mid = {name: value[::-1] for name, value in cm.items()}
    last, ys = lax.scan(step, (b, s0), (upper, mid, lower, h[::-1]))
    if not stack:
        return last
    u = jnp.concatenate([ys[0][::-1], jnp.atleast_1d(b)])
    s = jnp.concatenate([ys[1][::-1], jnp.atleast_1d(s0)])
    return u, s


def _stages(grid):
    return tuple(int(np.searchsorted(grid, np.log(a))) for a in A_STAGES) + (0,)


def _hermite(grid, y, dy, N):
    """Cubic Hermite interpolation of (y, dy) on the ascending ``grid`` at the (static) points ``N``."""
    i = np.clip(np.searchsorted(grid, N, side='right') - 1, 0, grid.size - 2)
    dn = grid[i + 1] - grid[i]
    t = (N - grid[i]) / dn
    h00, h10 = (1. + 2. * t) * (1. - t)**2, t * (1. - t)**2
    h01, h11 = t**2 * (3. - 2. * t), t**2 * (t - 1.)
    return h00 * y[i] + h10 * dn * dy[i] + h01 * y[i + 1] + h11 * dn * dy[i + 1]


def _solve_one(b, alpha_K, h, omega_b, omega_cdm, w0, wa, m_ncdm, N_ur, omega_ncdm, Omega_smg, eta, grid, deg_ncdm, T_ncdm, T_cmb, with_eft, with_growth=False):
    """One model: the secant search on alpha_M today, then the history on ``eta`` (a static numpy grid)."""
    cosmo = dict(h=h, omega_b=omega_b, omega_cdm=omega_cdm, w0=w0, wa=wa, m_ncdm=m_ncdm, N_ur=N_ur, omega_ncdm=omega_ncdm, Omega_smg=Omega_smg,
                 deg_ncdm=deg_ncdm, T_ncdm=T_ncdm, T_cmb=T_cmb)
    steps = np.diff(grid)
    cn = _coefficients(jnp.asarray(grid), cosmo)
    cm = _coefficients(jnp.asarray(0.5 * (grid[1:] + grid[:-1])), cosmo)
    hs = jnp.asarray(steps)

    def history(s0):
        return _backward(b, s0, alpha_K, cn, cm, hs, stack=True)[0]

    # the linearised equation: u(A_START) is exactly linear in alpha_M today
    zero = 0. * b
    la, lb = _backward(b, zero, alpha_K, cn, cm, hs, linear=True)[0], _backward(b, zero + 1., alpha_K, cn, cm, hs, linear=True)[0]
    sb = -la / (lb - la)
    ub = history(sb)
    # the full equation, in stages: u = 0 imposed at a = 0.1, then 1e-2, 1e-3 and A_START. A trial history grows
    # backward by (1/a)^0.7, so at each stage the error left by the one before is still small where it is measured.
    # Each stage starts from the best value so far and a neighbour of it (two values that have converged onto each
    # other give the secant nothing to work with at the next stage).
    for index in _stages(grid):
        sa = sb + S_SEED
        ua = history(sa)

        def secant(carry, _):
            sa, ua, sb, ub = carry
            den = ub[index] - ua[index]
            ok = jnp.abs(den) > 0.
            sc = jnp.where(ok, sb - ub[index] * (sb - sa) / jnp.where(ok, den, 1.), sb)
            return (sb, ub, sc, history(sc)), None

        (sa, ua, sb, ub), _ = lax.scan(secant, (sa, ua, sb, ub), None, length=N_SECANT)
    s0, f0 = sb, ub[0]
    u, s = _backward(b, s0, alpha_K, cn, cm, hs, stack=True)
    ds = _rhs(u, s, cn, alpha_K)[1]
    toret = dict(history=jnp.isfinite(s0) & jnp.all(jnp.isfinite(u)) & jnp.all(jnp.isfinite(s)) & (jnp.abs(f0) < MISS_MAX) & (jnp.max(jnp.abs(u)) < U_CLIP),
                 alpha_M0=s0, miss=f0,
                 min_alpha_cs2=jnp.min(alpha_K * cn['Ode']), min_M2=jnp.exp(jnp.min(u)),
                 max_M2=jnp.exp(jnp.max(u)), max_alpha_B=jnp.max(-2. * s), min_alpha_B=jnp.min(-2. * s))
    if eta is None:
        return toret
    inside = eta >= grid[0]
    N = np.where(inside, eta, grid[0])
    ce = _coefficients(jnp.asarray(N), cosmo, derivs=True)
    ue = jnp.where(inside, _hermite(grid, u, s, N), 0.)
    se = jnp.where(inside, _hermite(grid, s, ds, N), 0.)
    dse = jnp.where(inside, _rhs(ue, se, ce, alpha_K)[1], 0.)          # the equation itself, so that S is the closed form
    toret.update(u=ue, alpha_M=se, dalpha_M=dse, Omega_de=ce['Ode'], w=ce['w'],
                 alpha_cs2=alpha_K * ce['Ode'], cs2=alpha_K * ce['Ode'] / (alpha_K + 6. * se**2))
    if with_eft:
        # the quasi-static source, as cosmoprimo.emulators.mochiclass.eft_finite_coefficients: alpha_1 = 0 identically,
        # alpha_2 = cs2num = (alpha_K + 6 alpha_M^2) c_s^2, mu^2 = -3 [alpha_B (xi alpha_M - 3/2 p'/H^2) + xi alpha_2]
        aB = -2. * se
        cs2num = jnp.where(inside, toret['alpha_cs2'], 0.)
        mu2 = -3. * (aB * (ce['xi'] * se - 1.5 * ce['dp']) + ce['xi'] * cs2num)
        aH = jnp.exp(jnp.asarray(N)) * jnp.sqrt(ce['E2']) * _H0_OVER_H
        toret.update(h1=jnp.exp(-ue), D0=aH**2 * mu2, N3=cs2num, N5=cs2num, mu2=mu2, aH=aH, E2=ce['E2'])
    if with_growth:
        toret.update(zip(('growth_D', 'growth_f'), _growth(u, s, cn, cm, hs, grid, eta, toret['history'])))
    return toret


def _growth(u, s, cn, cm, hs, grid, eta, history):
    r"""The closed-form growth relative to GR at ``eta``: :math:`D'' + (2 + H'/H) D' = \tfrac32 \Omega_m \mu D` with
    :math:`\mu = 1 / M_\ast^2` (no slip in the quasi-static limit: one coupling at every scale) against the same equation
    with :math:`\mu = 1`, RK4 forward over the solver's grid from :data:`A_GROWTH` (where the two start equal).
    Returns :math:`(D / D_{\rm GR}, f / f_{\rm GR})`; 1 before that and where no history was found."""
    i0 = int(np.searchsorted(grid, np.log(A_GROWTH)))
    late = grid[i0:]
    um = _hermite(grid, u, s, 0.5 * (late[1:] + late[:-1]))

    def coefficients(c, uu):
        # the clustering matter from R = 3 Omega_m + 4 Omega_r and Omega_m + Omega_r = 1 - Omega_DE
        return 2. + c['xi'], 1.5 * (4. * (1. - c['Ode']) - c['R']), jnp.exp(-uu)

    nodes = coefficients({name: value[i0:] for name, value in cn.items()}, u[i0:])
    mids = coefficients({name: value[i0:] for name, value in cm.items()}, um)

    def step(carry, x):
        (a0, b0, m0), (a1, b1, m1), (a2, b2, m2), dn = x

        def rk4(D, y, mu0, mu1, mu2):
            k1D, k1y = y, -a0 * y + b0 * mu0 * D
            k2D, k2y = y + 0.5 * dn * k1y, -a1 * (y + 0.5 * dn * k1y) + b1 * mu1 * (D + 0.5 * dn * k1D)
            k3D, k3y = y + 0.5 * dn * k2y, -a1 * (y + 0.5 * dn * k2y) + b1 * mu1 * (D + 0.5 * dn * k2D)
            k4D, k4y = y + dn * k3y, -a2 * (y + dn * k3y) + b2 * mu2 * (D + dn * k3D)
            return D + dn / 6. * (k1D + 2. * k2D + 2. * k3D + k4D), y + dn / 6. * (k1y + 2. * k2y + 2. * k3y + k4y)

        Dm, ym = rk4(carry[0], carry[1], m0, m1, m2)
        Dg, yg = rk4(carry[2], carry[3], 1., 1., 1.)
        return (Dm, ym, Dg, yg), (jnp.log(Dm / Dg), ym / Dm, yg / Dg)

    one = 1. + 0. * u[0]
    _, (lnratio, fm, fg) = lax.scan(step, (one, one, one, one), (tuple(value[:-1] for value in nodes), mids, tuple(value[1:] for value in nodes), hs[i0:]))
    lnratio = jnp.concatenate([jnp.atleast_1d(0. * one), lnratio])
    fm, fg = jnp.concatenate([jnp.atleast_1d(one), fm]), jnp.concatenate([jnp.atleast_1d(one), fg])
    N = np.where(eta >= late[0], eta, late[0])
    i = np.clip(np.searchsorted(late, N, side='right') - 1, 0, late.size - 2)
    t = (N - late[i]) / (late[i + 1] - late[i])
    rate = fm / fg
    ratio_D = jnp.exp(_hermite(late, lnratio, fm - fg, N))
    ratio_f = (1. - t) * rate[i] + t * rate[i + 1]
    return jnp.where(history, ratio_D, 1.), jnp.where(history, ratio_f, 1.)


@functools.lru_cache(maxsize=None)
def _compiled(eta_key, with_omega_ncdm, with_Omega_smg, deg_ncdm, T_ncdm, T_cmb, with_eft, n_grid, with_growth=False):
    """The solver of a batch of models, compiled once per configuration and output grid."""
    grid = default_grid(*n_grid)
    eta = None if eta_key is None else np.frombuffer(eta_key, dtype='f8')

    def one(b, alpha_K, h, omega_b, omega_cdm, w0, wa, m_ncdm, N_ur, omega_ncdm, Omega_smg):
        return _solve_one(b, alpha_K, h, omega_b, omega_cdm, w0, wa, m_ncdm, N_ur, omega_ncdm if with_omega_ncdm else None,
                          Omega_smg if with_Omega_smg else None, eta, grid, deg_ncdm, T_ncdm, T_cmb, with_eft, with_growth)

    return jax.jit(jax.vmap(one))


def _run(lnM2_0, alpha_K=None, eta=None, with_eft=False, with_growth=False, chunk=CHUNK, n_grid=(N_EARLY, N_LATE), **cosmo):
    """Broadcast the inputs, solve, and give the outputs the broadcast shape (plus eta's)."""
    bad = set(cosmo) - set(_COSMO_KEYS)
    if bad:
        raise TypeError('unexpected argument(s) {}; expected one of {}'.format(sorted(bad), list(_COSMO_KEYS)))
    cosmo = {**_COSMO_DEFAULTS, **cosmo}
    # deg_ncdm, T_ncdm and T_cmb are constants of a compiled solver; a traced T_cmb (a pipeline that hands every parameter
    # of the cosmology as a traced value, fixed ones included) goes through the traced branch as it is
    traced_T_cmb = use_jax(cosmo['T_cmb'], tracer_only=True)
    static = (float(cosmo['deg_ncdm']), float(cosmo['T_ncdm']), cosmo['T_cmb'] if traced_T_cmb else float(cosmo['T_cmb']))
    with_omega_ncdm, with_Omega_smg = cosmo['omega_ncdm'] is not None, cosmo['Omega_smg'] is not None
    if alpha_K is None:
        alpha_K = ALPHA_K_DEFAULT
    args = [lnM2_0, alpha_K] + [cosmo[name] for name in _COSMO_ARRAYS] + [cosmo['omega_ncdm'] if with_omega_ncdm else 0., cosmo['Omega_smg'] if with_Omega_smg else 0.]
    traced = traced_T_cmb or use_jax(*args, tracer_only=True)
    eta_shape = None
    if eta is not None:
        eta = np.asarray(eta, dtype='f8')
        eta_shape, eta = eta.shape, np.ascontiguousarray(eta.ravel())
    if traced:
        args = jnp.broadcast_arrays(*(jnp.asarray(arg, dtype='f8') for arg in args))
        shape = args[0].shape
        grid = default_grid(*n_grid)
        fun = lambda *a: _solve_one(*a[:9], a[9] if with_omega_ncdm else None, a[10] if with_Omega_smg else None, eta, grid, *static, with_eft, with_growth)   # noqa: E731
        for _ in shape:
            fun = jax.vmap(fun)
        out = fun(*args)
    else:
        args = np.broadcast_arrays(*(np.asarray(arg, dtype='f8') for arg in args))
        shape = args[0].shape
        args = [arg.ravel() for arg in args]
        fun = _compiled(None if eta is None else eta.tobytes(), with_omega_ncdm, with_Omega_smg, *static, with_eft, tuple(int(n) for n in n_grid), bool(with_growth))
        size = args[0].size
        pieces = []
        for start in range(0, size, chunk):
            sl = slice(start, min(start + chunk, size))
            pieces.append({name: np.asarray(value) for name, value in fun(*(jnp.asarray(arg[sl]) for arg in args)).items()})
        out = {name: np.concatenate([piece[name] for piece in pieces], axis=0) for name in pieces[0]} if pieces else {}
        out = {name: value.reshape(shape + value.shape[1:]) for name, value in out.items()}
    if eta is not None:
        out = {name: value.reshape(value.shape[:-1] + eta_shape) if value.ndim > len(shape) else value for name, value in out.items()}
    return out


# --------------------------------------------------------------------------------------
# public interface
# --------------------------------------------------------------------------------------
def solve(lnM2_0, alpha_K=ALPHA_K_DEFAULT, eta=None, **cosmo):
    r"""
    The history at :math:`\eta = \ln a` (default: 512 points on ``[XNOW - 0.2, 0]``).

    Parameters
    ----------
    lnM2_0 : array_like
        :math:`\ln(M_\ast^2 / M_{\rm Pl}^2)` today. Either sign.
    alpha_K : array_like, default=ALPHA_K_DEFAULT
        The kineticity, positive: the scalar's gradient margin is :math:`\alpha_K \Omega_{\rm DE}`.
    eta : array_like, default=None
        :math:`\ln a` nodes, a fixed (numpy) grid of any shape. Before :data:`A_START` the functions are zero.
    **cosmo
        The background, as ``cosmoprimo.emulators.mochiclass.background``: ``h``, ``omega_b``, ``omega_cdm``, ``w0``,
        ``wa``, ``m_ncdm``, ``deg_ncdm``, ``T_ncdm``, ``N_ur``, ``T_cmb``, ``omega_ncdm``, ``Omega_smg``.

    Returns
    -------
    history : dict
        Scalars for each model (the inputs broadcast): ``history`` (a solution was found), ``alpha_M0``
        (:math:`\alpha_M` today), ``miss`` (:math:`u` at :data:`A_START`, zero up to round-off), ``min_alpha_cs2``,
        ``min_M2``, ``max_M2``, ``max_alpha_B``, ``min_alpha_B``. Arrays over ``eta``: ``u``, ``alpha_M``, ``dalpha_M`` (:math:`d\alpha_M / d\ln a`), ``Omega_de``,
        ``w``, ``alpha_cs2`` (:math:`(\alpha_K + 6 \alpha_M^2) c_s^2 = \alpha_K \Omega_{\rm DE}`), ``cs2`` (:math:`c_s^2`).
        numpy, or jax.numpy under a trace.
    """
    if eta is None:
        eta = np.linspace(XNOW - 0.2, 0., 512)
    return _run(lnM2_0, alpha_K=alpha_K, eta=eta, **cosmo)


def stable(lnM2_0, alpha_K=ALPHA_K_DEFAULT, **cosmo):
    r"""
    ``True`` where mochi_class would run the model: a history was found and the braiding stays below
    :data:`ALPHA_B_MAX` (mochi_class refuses :math:`\alpha_B \geq 2`, which a strongly negative ``lnM2_0`` reaches:
    :math:`\alpha_B = -2 \alpha_M` is largest today). The scalar's gradient condition holds by construction for
    every background and either sign of ``lnM2_0``, there is no ghost (:math:`\alpha_K > 0`),
    :math:`\alpha_T = 0`, :math:`M_\ast^2 > 0`, and no slip has no pole in :math:`\mu(k)`.
    Traces under ``jax.jit`` / ``jax.vmap``. Solved on the coarse grid :data:`GATE_GRID` (:math:`\alpha_M` today to
    :math:`10^{-4}`; the same verdict as the fine grid at 4546 points of the production box, four values of the endpoint).
    """
    s = _run(lnM2_0, alpha_K=alpha_K, n_grid=GATE_GRID, **cosmo)
    xnp = jnp if use_jax(*s.values(), tracer_only=True) else np
    return s['history'] & (xnp.asarray(alpha_K) > 0.) & (s['min_alpha_cs2'] > 0.) & (s['max_alpha_B'] < ALPHA_B_MAX)


def growth(z, lnM2_0, alpha_K=ALPHA_K_DEFAULT, n_grid=None, **cosmo):
    r"""
    The closed-form linear growth of the model relative to GR on the same background, at the redshifts ``z`` (a fixed
    numpy grid): :math:`(D / D_{\rm GR}, f / f_{\rm GR})`, from the growth equation with
    :math:`G_{\rm eff} / G = 1 / M_\ast^2(a)`. No Boltzmann code; traces under ``jax.jit`` / ``jax.vmap`` in the model
    and background parameters.

    What it is for: a divisor. Against mochi_class over the production box (7499 points, 2026-12-17) it reproduces
    :math:`P_{\rm lin} / P_{\rm GR}` at :math:`k \geq 0.02\,{\rm Mpc}^{-1}` to 0.02% at the median and 0.07% at the 95th
    percentile, and :math:`f \sigma_8` to 0.01% and 0.05%, where the modification itself is 4.5% and 18%; an emulator
    that divides by it fits that remainder. Below :math:`k \simeq 0.01\,{\rm Mpc}^{-1}` the response is scale dependent
    and it is not the whole of it. The inputs broadcast and ``z``'s shape comes last; 1 where no history is found.

    ``n_grid``: the solver's grid ``(n_early, n_late)``; default the fine one, ``(N_EARLY, N_LATE)``. On
    :data:`GATE_GRID`, the grid of :func:`stable`, the ratios differ from the fine grid's by 2e-5 to 2e-4, smoothly
    in the parameters (the grid is fixed in ln a), at 13 times fewer sequential steps: as good a divisor, and what a
    sampler on a GPU can afford (0.7 s a batch on the fine grid whatever the batch, 2026-12-18). A file is read
    with the grid it was fitted with: the two are two growth models of an emulator (``emulators.cosmology.MODIFIED_GROWTH``).
    """
    n_grid = (N_EARLY, N_LATE) if n_grid is None else tuple(int(n) for n in n_grid)
    s = _run(lnM2_0, alpha_K=alpha_K, eta=-np.log1p(np.asarray(z, dtype='f8')), with_growth=True, n_grid=n_grid, **cosmo)
    return s['growth_D'], s['growth_f']


def alphas(a, lnM2_0, alpha_K=ALPHA_K_DEFAULT, **cosmo):
    r""":math:`(\alpha_B, \alpha_M, \alpha_T, d\alpha_B / d\ln a, M_\ast^2)` at the scale factors ``a`` (a fixed numpy
    grid), in the order of ``cosmoprimo.emulators.mochiclass.alphas_hill_valley``; the model parameters broadcast and
    ``a``'s shape comes last."""
    s = _run(lnM2_0, alpha_K=alpha_K, eta=np.log(np.asarray(a, dtype='f8')), **cosmo)
    xnp = jnp if use_jax(*s.values(), tracer_only=True) else np
    return -2. * s['alpha_M'], s['alpha_M'], xnp.zeros_like(s['alpha_M']), -2. * s['dalpha_M'], xnp.exp(s['u'])


def _concrete(name, *values):
    if use_jax(*values, tracer_only=True):
        raise TypeError('{} builds arrays for one model and takes concrete parameters; under a trace use solve'.format(name))


def alphas_table(lnM2_0, alpha_K=ALPHA_K_DEFAULT, lna=None, **cosmo):
    r"""
    The table of mochi_class' ``gravity_model = external_alphas`` for one model with concrete parameters: columns
    :math:`\ln a, \alpha_K, \alpha_B, \alpha_M, \alpha_T` on :func:`table_grid` (or ``lna``), from
    :math:`a = 10^{-14}`; :math:`\alpha_B` is :math:`-2 \alpha_M` to the last bit.
    """
    from cosmoprimo.cosmology import CosmologyComputationError
    _concrete('alphas_table', lnM2_0, alpha_K, *cosmo.values())
    lna = table_grid() if lna is None else np.asarray(lna, dtype='f8').ravel()
    s = _run(float(lnM2_0), alpha_K=float(alpha_K), eta=lna, **cosmo)
    aM = np.asarray(s['alpha_M'], dtype='f8')
    if not bool(s['history']) or not np.all(np.isfinite(aM)):
        raise CosmologyComputationError('noslip_endpoint: no history for lnM2_0 = {}, alpha_K = {}'.format(lnM2_0, alpha_K))
    return np.column_stack([lna, np.full_like(lna, float(alpha_K)), -2. * aM, aM, np.zeros_like(lna)])


def eft_finite_coefficients(lnM2_0, eta, alpha_K=ALPHA_K_DEFAULT, **cosmo):
    r"""
    The finite coefficients of the quasi-static source at :math:`\eta = \ln a`, the keys of
    ``cosmoprimo.emulators.mochiclass.eft_finite_coefficients``: ``h1`` :math:`= 1 / M_\ast^2`, ``D0``
    (:math:`(h/{\rm Mpc})^2`), ``N3`` and ``N5`` (the same array: no slip has :math:`\mu = h_1` at every
    :math:`k`), plus ``mu2``, ``aH`` (:math:`h/{\rm Mpc}`), ``cs2num``, ``alpha_1`` (zero) and ``noslip = True``.
    """
    s = _run(lnM2_0, alpha_K=alpha_K, eta=eta, with_eft=True, **cosmo)
    xnp = jnp if use_jax(*s.values(), tracer_only=True) else np
    toret = {name: s[name] for name in ('h1', 'D0', 'N3', 'mu2', 'aH', 'history')}
    toret.update(N5=toret['N3'], cs2num=toret['N3'], alpha_1=xnp.zeros_like(toret['N3']), noslip=True)
    return toret


def eft_interpolators(lnM2_0, eta=None, alpha_K=ALPHA_K_DEFAULT, xnow=XNOW, extrapolate=True, **cosmo):
    """The quasi-static source as fkptjax's interpolators (scipy CubicSplines of eta; D0 in (h/Mpc)^2), for one
    model with concrete parameters: the keys of ``mochiclassy.Background.eft_interpolators()``. N5 is the SAME
    spline object as N3, so that fkptjax takes mu = h1."""
    from scipy.interpolate import CubicSpline
    from cosmoprimo.cosmology import CosmologyComputationError
    _concrete('eft_interpolators', lnM2_0, alpha_K, *cosmo.values())
    if eta is None:
        eta = np.linspace(xnow - 0.2, 0., 512)
    eta = np.unique(np.asarray(eta, dtype='f8').ravel())
    values = eft_finite_coefficients(lnM2_0, eta, alpha_K=alpha_K, **cosmo)
    if not bool(values['history']):
        raise CosmologyComputationError('noslip_endpoint: no history for lnM2_0 = {}, alpha_K = {}'.format(lnM2_0, alpha_K))
    toret = {}
    for name, key in EFT_FINITE_KEYS.items():
        if name == 'N5':
            toret[key] = toret[EFT_FINITE_KEYS['N3']]
            continue
        value = np.asarray(values[name], dtype='f8')
        if not np.all(np.isfinite(value)):
            raise CosmologyComputationError('noslip_endpoint: {}(eta) is not finite'.format(name))
        toret[key] = CubicSpline(eta, value, extrapolate=extrapolate)
    return toret

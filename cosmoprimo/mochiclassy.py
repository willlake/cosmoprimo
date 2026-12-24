"""Cosmological calculation with the Boltzmann code MochiCLASS."""

import numpy as np

from pyclass import mochiclass

from .cosmology import BaseEngine, CosmologyInputError, CosmologyComputationError
from . import classy


# Input parameters that switch on the scalar-modified-gravity (smg) sector.
_smg_parameters = ('gravity_model', 'expansion_model', 'parameters_smg', 'expansion_smg', 'Omega_smg')

# mochi_class' gravity models this engine can also take as SCALAR parameters, mapped to the names
# of their ``parameters_smg`` entries in mochi_class' order (gravity_smg/gravity_models_smg.c).
# Same names and order as the 'heftcamb' engine, so the same call describes the same model on
# either engine, and each coefficient can be a top-level Cosmology parameter -- which is what a
# sampler (desilike) needs: one scalar per parameter, rather than one list. hill_valley's tau and
# r are spelled tau_smg and r_smg here: 'tau' is cosmoprimo's alias of tau_reio and 'r' its
# tensor-to-scalar ratio, so the bare names could never reach the engine.
_parameters_smg_names = {
    'propto_omega': ('c_K', 'c_B', 'c_M', 'c_T', 'M2_ini'),
    'hill_valley': ('alpha_K', 'c_M', 'tau_smg', 'a_t', 'r_smg', 'M2_ini'),
}
_gravity_model_aliases = {'no_slip_gravity': 'hill_valley'}

# Softly Broken Shift Symmetric gravity (Calderon & Linder, arXiv:2611.07035), gravity_model='sbss': a covariant
# theory whose scalar is all of the dark energy, so mochi_class has no expansion_model for it (here
# expansion_model='sbss' is accepted and means the scalar's own expansion). mochi_class takes
# parameters_smg = [n, r, u_ref (, f_ini (, amp))]; the scalar inputs below are laid over it by
# MochiClassEngine._assemble_sbss_params ('r' is cosmoprimo's tensor-to-scalar ratio and 'r_smg' a
# hill_valley / propto_omega input, hence the suffix):
#   n_sbss        exponent of the kinetic term, 0 < n < 1/2
#   r_sbss        lambda_k / lambda_g
#   tu_sbss       the symmetry breaking u = dln V_g / dln a, as u_ref = 1e-7 sinh(tu_sbss): u EXTRAPOLATED to
#                 Omega_de = 1e-3 along its radiation-era scaling (mochi_class' own input)
#   tu_star_sbss  the same, for the value u actually HAS when Omega_de first reaches 1e-3: u_star = 1e-7 sinh(tu_star_sbss).
#                 Either one or the other; the one that is not given is derived (Background.sbss_pivot).
#   u_ref_sbss    u_ref itself, in place of tu_sbss
#   tf_sbss       braiding fraction x_g / Omega_de at the start, as a fraction of its healthy window:
#                 f_ini = 2n + tf_sbss [6n / (4n + 1) - 2n], 0 < tf_sbss < 1. Left out: the value with c_s^2 = 1.
#   f_ini_sbss    f_ini itself, in place of tf_sbss
_sbss_input_names = ('n_sbss', 'r_sbss', 'tu_sbss', 'tu_star_sbss', 'u_ref_sbss', 'tf_sbss', 'f_ini_sbss')
#: Dark energy fraction at which the symmetry breaking of SBSS gravity is quoted (mochi_class' _SBSS_OMEGA_REF_).
SBSS_OMEGA_REF = 1e-3

# No Slip gravity in its endpoint form (DESI-DR2-MG Parameterization/NoSlip_Endpoint_Model.md; the one-constant form
# of 2026-12-17), gravity_model='noslip_endpoint': alpha_B = -2 alpha_M, alpha_T = 0, on the w0wa background, with the
# Planck-mass history solved from the scalar's gradient condition (alpha_K + 6 alpha_M^2) c_s^2 = alpha_K Omega_DE
# (cosmoprimo.emulators.noslip_endpoint). It is not one of mochi_class' own models:
# MochiClassEngine._assemble_noslip_endpoint_params solves the history for the call's background and hands it over as
# a table (mochi_class' gravity_model = external_alphas). Scalar inputs:
#   lnM2_0      ln(M_*^2 / M_Pl^2) today, either sign: the model's one sampled parameter
#   alpha_K     the constant kineticity, the model's one fixed constant (default: noslip_endpoint.ALPHA_K_DEFAULT);
#               here it also enters the Planck-mass history (a shift of w by -alpha_K / 3 in its source)
_noslip_endpoint_input_names = ('lnM2_0',)
_noslip_endpoint_models = ('noslip_endpoint', 'no_slip_endpoint')
#: mochi_class' own stability tests are SKIPPED for the endpoint model (skip_stability_tests_smg = 'yes', unless the call
#: sets that key or a_min_stability_test_smg). The model is stable by construction at every time, with the margin
#: (alpha_K + 6 alpha_M^2) c_s^2 = alpha_K Omega_DE, which is proportional to Omega_DE: wherever Omega_DE is
#: below about 1e-8 that margin is under the round-off of the code's own c_s^2 (1e-11), and the test reports its
#: round-off. Measured 2026-12-15 (with the earlier positive-part source): started at a = 1e-6 (the default) it refuses every model; at 1e-2 it passes the
#: backgrounds the GR runs favour and refuses 16 of 17 models at w0 + wa = -3, where Omega_DE(a = 0.045) is 1e-10. The
#: test changes nothing in what is computed (spectra bit-identical with it on, off, or started anywhere). The braiding
#: limit alpha_B < 2 is not one of those tests and stays in force (cosmoprimo.emulators.noslip_endpoint.stable).
NOSLIP_ENDPOINT_SKIP_STABILITY = 'yes'


# The non-minimal Yukawa model (DESI-DR2-MG YukawaBasis/Nonminimal_Yukawa_basis.md, YukawaBasis/plan.md; 2026-12-23),
# gravity_model='nonminimal_yukawa': alpha_B = -alpha_M, alpha_T = 0, c_s^2 = 1, alpha_t = a_t0 Omega_phi(a) and
# k_star = kappa0 aH; the scalar is the dark energy and its density is derived (cosmoprimo.emulators.nonminimal_yukawa).
# It is not one of mochi_class' own models: MochiClassEngine._assemble_nonminimal_yukawa_params solves the history
# for the call's densities and hands it over as arrays (mochi_class' gravity_model = stable_params: M_*^2 - 1, D_kin,
# c_s^2; expansion_model = rho_de: the scalar's density). Scalar inputs:
#   a_t0        the strength, >= 0 (0 is GR, run at nonminimal_yukawa.A_T0_MIN)
#   a_t0_frac   in its place: the strength as a fraction of the edge of its box, a_t0 = a_t0_frac (2 + kappa0 / 75)
#               (nonminimal_yukawa.a_t0_max): the box is a rectangle in (a_t0_frac, lnkappa0), which is what an
#               emulator's nodes need, as hill_valley's mfrac_smg
#   lnkappa0    ln(k_star / aH), the sampled form; or kappa0 itself
_nonminimal_yukawa_input_names = ('a_t0', 'a_t0_frac', 'lnkappa0', 'kappa0')
_nonminimal_yukawa_models = ('nonminimal_yukawa', 'nmyk')
#: What mochi_class is told for the model, unless the call sets the key. GR before z = 99 (the modification is below
#: 1e-9 there). The stability tests of the perturbations stay on, from a = 0.01. The MATHEMATICAL stability test (the
#: scalar's homogeneous solutions growing faster than exp_rate_smg H0) is off: next to a_t0 = 0 it misfires on a
#: deterministic 1% of the models (2 of 245 on the strip a_t0 <= 0.03 of the production box, 2026-12-23: "faster than
#: 1.00*H0" at a_t0 = 1e-4 and 1e-3, where every coefficient is below 1e-6), and what is computed is the same with it
#: on or off wherever it passes.
NONMINIMAL_YUKAWA_SETTINGS = dict(method_gr_smg='on', z_gr_smg=99., skip_stability_tests_smg='no', a_min_stability_test_smg=1e-2,
                                  skip_math_stability_smg='yes', pert_initial_conditions_smg='zero', method_qs_smg='automatic')


def sbss_u_ref(tu):
    """``u = 1e-7 sinh(t_u)``, the sampling variable of arXiv:2611.07035 (its eq. C.2)."""
    return 1e-7 * np.sinh(tu)


def sbss_tu(u):
    """Inverse of :func:`sbss_u_ref`."""
    return np.arcsinh(1e7 * np.asarray(u, dtype='f8'))


def sbss_f_window(n):
    """Healthy window of the braiding fraction ``x_g / Omega_de`` of SBSS gravity in the radiation era:
    gradient instability below ``2n``, ghost above ``6n / (4n + 1)``."""
    return 2. * n, 6. * n / (4. * n + 1.)


def sbss_f_baseline(n):
    """Braiding fraction with ``c_s^2 = 1`` in the radiation era: the baseline of arXiv:2611.07035."""
    return 6. * n * (1. - n) / (2. + n - 4. * n**2)


def sbss_pivot(table, n, u_ref, Omega_ref=SBSS_OMEGA_REF):
    r"""
    Softly Broken Shift Symmetric gravity: the symmetry breaking :math:`u = d\ln V_g / d\ln a` when the dark
    energy fraction first reaches ``Omega_ref``, read off mochi_class' background ``table``.

    ``u_ref``, mochi_class' input, is :math:`u` extrapolated to that reference along the scaling of the
    radiation era, :math:`u \propto \Omega_{\rm de}^{s}`, :math:`s = (5 - 4n) / [2 (2 - n)]`; the value
    reached is smaller, by a factor that depends on :math:`n` and on the initial braiding fraction (0.84 for
    :math:`n = 1/4`, 0.70 for :math:`n = 1/8` at the baseline). It is obtained from the field:
    :math:`u = -\lambda_g \varphi\, d\ln\varphi / d\ln a \propto e^{\phi} \phi' / (aH)` for mochi_class'
    :math:`\phi = \ln\varphi`, equal to :math:`u_{\rm ref} (\Omega_{\rm de} / 10^{-3})^{s}` in the first row.

    Returns a dict: ``u_star``, ``tu_star`` (:math:`{\rm asinh}(10^{7} u_\star)`), ``z_star``, and ``u_ref``,
    ``tu`` of the input; ``u_star``, ``tu_star``, ``z_star`` are NaN if the fraction never crosses the reference
    upwards in the table.
    """
    from scipy import interpolate, optimize
    names = table.dtype.names or ()
    for name in ('(.)rho_smg', 'phi_smg', "phi'"):
        if name not in names:
            raise CosmologyInputError('mochi_class did not output "{}": sbss_pivot needs gravity_model="sbss"'.format(name))
    a = 1. / (1. + table['z'])
    order = np.argsort(a)
    a, H = a[order], table['H [1/Mpc]'][order]
    lna = np.log(a)
    Omega_de = table['(.)rho_smg'][order] / H**2
    toret = {'u_ref': float(u_ref), 'tu': float(sbss_tu(u_ref)), 'u_star': np.nan, 'tu_star': np.nan, 'z_star': np.nan}
    y = np.log(Omega_de / Omega_ref)
    index = np.flatnonzero((y[:-1] < 0.) & (y[1:] >= 0.))
    if not index.size:
        return toret
    i = index[0]
    sl = slice(max(i - 20, 0), i + 22)
    N = optimize.brentq(interpolate.CubicSpline(lna[sl], y[sl]), lna[i], lna[i + 1], xtol=1e-14)
    toret['z_star'] = float(np.expm1(-N))
    if u_ref == 0.:
        toret.update(u_star=0., tu_star=0.)
        return toret
    s = (5. - 4. * n) / (2. * (2. - n))
    phi, dphi = table['phi_smg'][order], table["phi'"][order] / (a * H)
    ln_u = np.log(abs(u_ref)) + s * y[0] + (phi - phi[0]) + np.log(dphi / dphi[0])
    u_star = np.sign(u_ref) * np.exp(float(interpolate.CubicSpline(lna[sl], ln_u[sl])(N)))
    toret.update(u_star=float(u_star), tu_star=float(sbss_tu(u_star)))
    return toret

# Initial guess of Omega_smg for mochi_class' closure equation (the first entry of expansion_smg);
# only has to be in the ballpark of 1 - Omega_m.
_omega_smg_guess = 0.7

# Verbosity at which mochi_class writes the alpha-functions, M_*^2 and the EFT
# combinations (cs2num, lambda_i) to the background table; required by
# :meth:`Background.h1`, :meth:`Background.h3` and :meth:`Background.h5`.
_output_background_smg = 3


class MochiClassEngine(classy.ClassEngine):

    """Engine for the Boltzmann code mochiclass."""

    name = 'mochiclass'

    _default_cosmological_parameters = dict()
    #: Inputs this engine reads beyond the cosmology's own parameters: the smg switches, the
    #: Horndeski coefficients by name (scalar inputs laid over ``parameters_smg``, see
    #: :meth:`_assemble_smg_params`), the coupling / running reparametrisations and their caps,
    #: and the mochi_class precision switches a pipeline sets. Declared so that code which checks
    #: parameter names against the cosmology -- the cosmology emulator's `clone` guard -- knows
    #: them: a sampled ``c_M`` is a legitimate input of a mochiclass cosmology (2026-10-18).
    _extra_input_parameters = frozenset(_smg_parameters) | frozenset(
        name for names in _parameters_smg_names.values() for name in names) | frozenset(
        ('r_smg', 'm_smg', 'mfrac_smg', 'dlnm2_max', 'dlnm2_early_max', 'a_early', 'c_M_max',
         'pert_ic_tolerance_smg', 'skip_stability_tests_smg', 'output_background_smg', 'a_min_stability_test_smg')) | frozenset(_sbss_input_names) | frozenset(
        _noslip_endpoint_input_names) | frozenset(_nonminimal_yukawa_input_names) | frozenset(('skip_math_stability_smg',))

    def _set_classy(self, params):

        if any(name in params for name in _smg_parameters):
            params = dict(params)
            # Only raise verbosity, never lower a user-provided value.
            params['output_background_smg'] = max(int(params.get('output_background_smg', 0)), _output_background_smg)
            params = self._assemble_smg_params(params)

        class _ClassEngine(mochiclass.ClassEngine):

            _smg_table_file = None

            def compute(self, tasks):
                try:
                    return super(_ClassEngine, self).compute(tasks)
                except mochiclass.ClassInputError as exc:
                    raise CosmologyInputError from exc
                except mochiclass.ClassComputationError as exc:
                    raise CosmologyComputationError from exc
                finally:
                    # the table of gravity_model='noslip_endpoint': read with the background, the first thing computed
                    if self._smg_table_file is not None:
                        _remove_smg_table(self._smg_table_file)
                        self._smg_table_file = None

        self.classy = _ClassEngine(params=params)
        self.classy._smg_table_file = getattr(self, '_smg_table_file', None)

    def _assemble_smg_params(self, params):
        r"""
        Turn scalar inputs into mochi_class' list-valued ones.

        Two translations, both so that the smg sector can be driven by ordinary scalar
        ``Cosmology`` parameters (the form a sampler works with) instead of mochi_class' lists:

        - **Horndeski coefficients.** For a known ``gravity_model`` (see
          :data:`_parameters_smg_names`), the coefficients may be given by name -- ``c_B=1.``
          rather than ``parameters_smg=[c_K, 1., c_M, c_T, M2_ini]``. A name given alongside
          ``parameters_smg`` overrides that entry; without ``parameters_smg`` all names are
          required. The scalar names are removed from the CLASS input, which does not know them.
        - **w0waCDM background.** With ``expansion_model='wowa'`` (and no fluid, ``Omega_fld=0``),
          ``expansion_smg=[Omega_smg guess, w0, wa]`` is built from the standard ``w0_fld`` /
          ``wa_fld`` parameters; with an explicit ``expansion_smg``, a ``w0_fld`` / ``wa_fld``
          away from its LCDM default (-1, 0) overrides the matching entry and the others are kept.
          The fluid keys are then dropped from the CLASS input: there is no fluid, the smg
          sector carries the expansion.

        Nothing changes for a call that spells everything the mochi_class way.
        """
        gravity_model = params.get('gravity_model', None)
        self._sbss = None
        self._noslip_endpoint = None
        self._nonminimal_yukawa = None
        self._smg_table_file = None
        if gravity_model is not None and str(gravity_model).lower() in ('sbss', 'softly_broken_shift_symmetry'):
            return self._assemble_sbss_params(params)
        if gravity_model is not None and str(gravity_model).lower() in _nonminimal_yukawa_models:
            # the model becomes arrays of mochi_class' stable basis and its own expansion: nothing below applies
            return self._assemble_nonminimal_yukawa_params(params)
        if any(name in params for name in _nonminimal_yukawa_input_names):
            raise CosmologyInputError('{} are inputs of gravity_model="nonminimal_yukawa", not of {!r}'.format(
                                      ', '.join(name for name in _nonminimal_yukawa_input_names if name in params), gravity_model))
        if gravity_model is not None and str(gravity_model).lower() in _noslip_endpoint_models:
            # the model becomes a table, and the call goes on as mochi_class' own external_alphas (the w0wa block below)
            params = self._assemble_noslip_endpoint_params(params)
            gravity_model = params['gravity_model']
        elif any(name in params for name in _noslip_endpoint_input_names):
            raise CosmologyInputError('{} are inputs of gravity_model="noslip_endpoint", not of {!r}'.format(
                                      ', '.join(name for name in _noslip_endpoint_input_names if name in params), gravity_model))
        if any(name in params for name in _sbss_input_names):
            raise CosmologyInputError('{} are inputs of gravity_model="sbss", not of {!r}'.format(
                                      ', '.join(name for name in _sbss_input_names if name in params), gravity_model))
        if gravity_model is not None:
            model = _gravity_model_aliases.get(str(gravity_model), str(gravity_model))
            names = _parameters_smg_names.get(model, None)
            if names is not None:
                given = {name: params.pop(name) for name in names if name in params}
                # hill_valley: the running amplitude m_smg = c_M / tau_smg as an input in place of
                # c_M (M_*^2 = exp(m sech^2 u), so the data-allowed region is a rectangle in m and a
                # thin wedge in c_M -- which is what an emulator expands over; 2026-10-05). Given
                # alongside tau_smg it sets c_M; a c_M given as well is overridden.
                # ... or its fraction of the allowed range, mfrac_smg = m / m_max(tau, a_t) with
                # m_max from the caps `dlnm2_max` (late) and `dlnm2_early_max` at `a_early`
                # (cosmoprimo.emulators.mochiclass.hill_valley_running_max); the caps travel as
                # inputs of the same names and are popped here too.
                caps = {name: params.pop(name) for name in ('dlnm2_max', 'dlnm2_early_max', 'a_early', 'c_M_max') if name in params}
                if 'mfrac_smg' in params:
                    mfrac = params.pop('mfrac_smg')
                    if model != 'hill_valley':
                        raise CosmologyInputError(f'mfrac_smg is a hill_valley input, not {model!r}')
                    if 'dlnm2_max' not in caps:
                        raise CosmologyInputError('mfrac_smg given without dlnm2_max')
                    tau = given.get('tau_smg', None); a_t = given.get('a_t', None)
                    if tau is None or a_t is None:
                        raise CosmologyInputError('gravity_model=hill_valley: mfrac_smg given without tau_smg / a_t')
                    from .emulators.mochiclass import hill_valley_running_max
                    m_max = float(hill_valley_running_max(float(tau), float(a_t), float(caps['dlnm2_max']),
                                                          early_max=caps.get('dlnm2_early_max', None), a_early=caps.get('a_early', 1e-3),
                                                          c_M_max=caps.get('c_M_max', None)))
                    params['m_smg'] = float(mfrac) * m_max
                # propto_omega: the no-slip relation alpha_B = -r alpha_M as an input `r_smg` (the name
                # hill_valley gives the same ratio), i.e. c_B = -r_smg c_M at every call, so that a
                # pipeline sampling c_M alone drives both parametrisations the same way (2026-10-05).
                # A c_B given alongside is overridden.
                if 'r_smg' in params and model != 'hill_valley':
                    r_smg = params.pop('r_smg')
                    if model != 'propto_omega':
                        raise CosmologyInputError(f'r_smg (c_B = -r_smg c_M) is a propto_omega / hill_valley input, not {model!r}')
                    c_M = given.get('c_M', None)
                    if c_M is None:
                        values = params.get('parameters_smg', None)
                        if values is None:
                            raise CosmologyInputError('gravity_model=propto_omega: r_smg given without c_M')
                        c_M = ([float(v) for v in values.split(',')] if isinstance(values, str) else list(values))[names.index('c_M')]
                    given['c_B'] = -float(r_smg) * float(c_M)
                if 'm_smg' in params:
                    m_smg = params.pop('m_smg')
                    if model == 'hill_valley':
                        tau = given.get('tau_smg', None)
                        if tau is None:
                            values = params.get('parameters_smg', None)
                            if values is None:
                                raise CosmologyInputError('gravity_model=hill_valley: m_smg given without tau_smg')
                            tau = ([float(v) for v in values.split(',')] if isinstance(values, str) else list(values))[names.index('tau_smg')]
                        given['c_M'] = float(m_smg) * float(tau)
                    else:
                        raise CosmologyInputError(f'm_smg (= c_M / tau_smg) is a hill_valley input, not {model!r}')
                if given:
                    values = params.get('parameters_smg', None)
                    if values is None:
                        missing = [name for name in names if name not in given]
                        if missing:
                            raise CosmologyInputError('gravity_model={!r}: parameters_smg not given and {} missing among the '
                                                      'scalar coefficients; it takes {}'.format(model, ', '.join(missing), ', '.join(names)))
                        values = [given[name] for name in names]
                    else:
                        if isinstance(values, str):
                            values = [float(v) for v in values.split(',')]
                        values = [float(v) for v in values]
                        if len(values) != len(names):
                            raise CosmologyInputError('gravity_model={!r} takes parameters_smg = [{}], got {} entries'.format(
                                                      model, ', '.join(names), len(values)))
                        values = [float(given.get(name, value)) for name, value in zip(names, values)]
                    params['parameters_smg'] = [float(v) for v in values]
        if params.get('expansion_model', None) == 'wowa' and not float(params.get('Omega_fld', 0.)):
            w0, wa = float(self._params['w0_fld']), float(self._params['wa_fld'])
            expansion_smg = params.get('expansion_smg', None)
            if expansion_smg is None:
                params['expansion_smg'] = [_omega_smg_guess, w0, wa]
            else:
                # Entry-wise: a w0_fld / wa_fld away from its LCDM default (-1, 0) wins over the
                # matching expansion_smg entry, the others are kept. (A sampled value that lands
                # exactly on the default is indistinguishable from "not given"; do not mix the
                # two spellings if that matters -- give w0_fld / wa_fld only.)
                if isinstance(expansion_smg, str):
                    expansion_smg = [float(v) for v in expansion_smg.split(',')]
                expansion_smg = [float(v) for v in expansion_smg]
                if w0 != -1.:
                    expansion_smg[1] = w0
                if wa != 0.:
                    expansion_smg[2] = wa
                params['expansion_smg'] = expansion_smg
            for name in ('w0_fld', 'wa_fld', 'cs2_fld', 'use_ppf', 'fluid_equation_of_state'):
                params.pop(name, None)
        return params


_smg_table_dir = []


def _smg_table_path():
    """A new file name in this process' directory of alpha tables (removed at exit)."""
    import atexit, os, shutil, tempfile, uuid
    if not _smg_table_dir or not os.path.isdir(_smg_table_dir[0]):
        _smg_table_dir[:] = [tempfile.mkdtemp(prefix='cosmoprimo_smg_')]
        atexit.register(shutil.rmtree, _smg_table_dir[0], ignore_errors=True)
    return os.path.join(_smg_table_dir[0], 'alphas_{}.dat'.format(uuid.uuid4().hex))


def _remove_smg_table(path):
    import os
    try:
        os.remove(path)
    except OSError:
        pass


def _assemble_noslip_endpoint_params(self, params):
    r"""
    No Slip gravity in its endpoint form, ``gravity_model='noslip_endpoint'``
    (``cosmoprimo.emulators.noslip_endpoint``): solve the Planck-mass history for this call's background and hand
    it to mochi_class as ``gravity_model = external_alphas`` with a table (:math:`\ln a`, :math:`\alpha_K`,
    :math:`\alpha_B = -2 \alpha_M`, :math:`\alpha_M`, :math:`\alpha_T = 0`) from :math:`a = 10^{-14}`.

    - ``lnM2_0`` (required): :math:`\ln(M_\ast^2 / M_{\rm Pl}^2)` today.
    - ``alpha_K`` (default ``noslip_endpoint.ALPHA_K_DEFAULT``): the kineticity, which also sets the gradient margin.
    - The background is the w0wa one of the call (``expansion_model='wowa'``, set if left out), with at most one
      massive-neutrino mass (several species of the same mass are fine).
    - mochi_class' own stability tests are skipped (``skip_stability_tests_smg`` = :data:`NOSLIP_ENDPOINT_SKIP_STABILITY`)
      unless the call sets that key or ``a_min_stability_test_smg``: the model is stable by construction at every time,
      and where :math:`\Omega_{\rm DE}` is tiny the margin is below the round-off of mochi_class' own :math:`c_s^2`.

    The table is a file of this process' temporary directory, removed once mochi_class has read it. The inputs are
    kept in ``self._noslip_endpoint``.
    """
    from .emulators import noslip_endpoint as nse
    params = dict(params)
    given = {name: params.pop(name) for name in _noslip_endpoint_input_names + ('alpha_K',) if name in params}
    if 'lnM2_0' not in given:
        raise CosmologyInputError('gravity_model="noslip_endpoint": lnM2_0 (ln(M_*^2 / M_Pl^2) today) is missing')
    if 'parameters_smg' in params or 'smg_file_name' in params:
        raise CosmologyInputError('gravity_model="noslip_endpoint" takes lnM2_0 (, alpha_K), not parameters_smg / smg_file_name')
    expansion_model = params.setdefault('expansion_model', 'wowa')
    if str(expansion_model) != 'wowa' or float(params.get('Omega_fld', 0.)):
        raise CosmologyInputError('gravity_model="noslip_endpoint" is defined on the w0wa background of the smg sector: '
                                  'expansion_model="wowa" and Omega_fld = 0, got {!r} and Omega_fld = {}'.format(expansion_model, params.get('Omega_fld', 0.)))
    lnM2_0 = float(given['lnM2_0'])
    alpha_K = float(given.get('alpha_K', nse.ALPHA_K_DEFAULT))
    if not alpha_K > 0. or not abs(lnM2_0) < nse.U_CLIP:
        raise CosmologyInputError('gravity_model="noslip_endpoint" needs alpha_K > 0 and |lnM2_0| < {:g}, got alpha_K = {:g}, lnM2_0 = {:g}'.format(
                                  nse.U_CLIP, alpha_K, lnM2_0))
    p = self._params
    h = float(p['h'])
    m_ncdm = np.ravel(np.asarray(p['m_ncdm'], dtype='f8')) if self['N_ncdm'] else np.zeros(0)
    if m_ncdm.size and not np.allclose(m_ncdm, m_ncdm[0], rtol=1e-12, atol=0.):
        raise CosmologyInputError('gravity_model="noslip_endpoint": the history is solved with one massive-neutrino mass, got m_ncdm = {}'.format(m_ncdm))
    T_ncdm = np.ravel(np.asarray(p['T_ncdm_over_cmb'], dtype='f8'))
    cosmo = dict(h=h, omega_b=float(p['Omega_b']) * h**2, omega_cdm=float(p['Omega_cdm']) * h**2, w0=float(p['w0_fld']), wa=float(p['wa_fld']),
                 N_ur=float(p['N_ur']), T_cmb=float(p['T_cmb']), m_ncdm=float(m_ncdm[0]) if m_ncdm.size else 0., deg_ncdm=float(m_ncdm.size),
                 T_ncdm=float(T_ncdm[0]) if (m_ncdm.size and T_ncdm.size) else nse.T_NCDM_DEFAULT)
    table = nse.alphas_table(lnM2_0, alpha_K=alpha_K, **cosmo)
    path = _smg_table_path()
    np.savetxt(path, table, fmt='%.17e')
    self._smg_table_file = path
    self._noslip_endpoint = dict(lnM2_0=lnM2_0, alpha_K=alpha_K, cosmo=cosmo)
    params.update(gravity_model='external_alphas', smg_file_name=path, parameters_smg=[1.])
    if 'skip_stability_tests_smg' not in params and 'a_min_stability_test_smg' not in params:
        params['skip_stability_tests_smg'] = NOSLIP_ENDPOINT_SKIP_STABILITY
    return params


def _assemble_nonminimal_yukawa_params(self, params):
    r"""
    The non-minimal Yukawa model, ``gravity_model='nonminimal_yukawa'`` (``cosmoprimo.emulators.nonminimal_yukawa``):
    solve the scalar's history for this call's densities and hand it to mochi_class as arrays,
    ``gravity_model = stable_params`` (:math:`M_\ast^2 - 1`, :math:`D_{\rm kin}`, :math:`c_s^2 = 1` on a
    :math:`\ln a` grid, the braiding today in ``parameters_smg``) with ``expansion_model = rho_de`` (the scalar's
    density, which is all of the dark energy: no cosmological constant, no fluid).

    - ``a_t0`` (the strength, :math:`\alpha_t = a_{t0} \Omega_\phi`, :math:`\geq 0`) or ``a_t0_frac``
      (:math:`a_{t0} / (2 + \kappa_0 / 75)`, its fraction of the edge of the model's box): one required.
    - ``lnkappa0`` or ``kappa0`` (one required): :math:`k_\star = \kappa_0 a H`.
    - The background is the model's own: ``w0_fld``, ``wa_fld`` away from (-1, 0), ``parameters_smg``,
      ``expansion_smg`` or a table file are refused. At most one massive-neutrino mass.
    - :data:`NONMINIMAL_YUKAWA_SETTINGS` unless the call sets the key.

    The inputs and the numbers of the solve are kept in ``self._nonminimal_yukawa``. Nothing here limits the inputs
    to the prior's box (``nonminimal_yukawa.stable``): the solver either finds the smooth history or raises.
    """
    from .emulators import nonminimal_yukawa as nmy
    params = dict(params)
    given = {name: params.pop(name) for name in _nonminimal_yukawa_input_names if name in params}
    if ('a_t0' in given) == ('a_t0_frac' in given):
        raise CosmologyInputError('gravity_model="nonminimal_yukawa" takes one of a_t0 (the strength) and a_t0_frac (its fraction of the edge)')
    if ('kappa0' in given) == ('lnkappa0' in given):
        raise CosmologyInputError('gravity_model="nonminimal_yukawa" takes one of lnkappa0 and kappa0 (k_star / aH)')
    for name in ('parameters_smg', 'smg_file_name', 'expansion_smg'):
        if name in params:
            raise CosmologyInputError('gravity_model="nonminimal_yukawa" takes a_t0 and lnkappa0, not {}'.format(name))
    expansion_model = params.get('expansion_model', 'rho_de')
    if str(expansion_model) != 'rho_de' or float(params.get('Omega_fld', 0.)) or float(params.get('Omega_Lambda', 0.)):
        raise CosmologyInputError('gravity_model="nonminimal_yukawa" derives its own expansion (expansion_model="rho_de", no fluid, '
                                  'no cosmological constant), got {!r}, Omega_fld = {}, Omega_Lambda = {}'.format(
                                  expansion_model, params.get('Omega_fld', 0.), params.get('Omega_Lambda', 0.)))
    p = self._params
    if float(p['w0_fld']) != -1. or float(p['wa_fld']) != 0.:
        raise CosmologyInputError('gravity_model="nonminimal_yukawa" has no w0_fld, wa_fld: the scalar is the dark energy, got '
                                  'w0_fld = {}, wa_fld = {}'.format(p['w0_fld'], p['wa_fld']))
    kappa0 = float(given['kappa0']) if 'kappa0' in given else float(np.exp(float(given['lnkappa0'])))
    a_t0 = float(given['a_t0']) if 'a_t0' in given else float(given['a_t0_frac']) * float(nmy.a_t0_max(kappa0))
    if not (a_t0 >= 0. and np.isfinite(a_t0) and kappa0 > 0. and np.isfinite(kappa0)):
        raise CosmologyInputError('gravity_model="nonminimal_yukawa" needs a_t0 >= 0 and kappa0 > 0, got a_t0 = {}, kappa0 = {}'.format(a_t0, kappa0))
    h = float(p['h'])
    m_ncdm = np.ravel(np.asarray(p['m_ncdm'], dtype='f8')) if self['N_ncdm'] else np.zeros(0)
    if m_ncdm.size and not np.allclose(m_ncdm, m_ncdm[0], rtol=1e-12, atol=0.):
        raise CosmologyInputError('gravity_model="nonminimal_yukawa": the history is solved with one massive-neutrino mass, got m_ncdm = {}'.format(m_ncdm))
    T_ncdm = np.ravel(np.asarray(p['T_ncdm_over_cmb'], dtype='f8'))
    cosmo = dict(h=h, omega_b=float(p['Omega_b']) * h**2, omega_cdm=float(p['Omega_cdm']) * h**2,
                 N_ur=float(p['N_ur']), T_cmb=float(p['T_cmb']), m_ncdm=float(m_ncdm[0]) if m_ncdm.size else 0., deg_ncdm=float(m_ncdm.size),
                 T_ncdm=float(T_ncdm[0]) if (m_ncdm.size and T_ncdm.size) else nmy.T_NCDM_DEFAULT)
    try:
        model = nmy.solve(a_t0, kappa0, **cosmo)
    except ValueError as exc:
        raise CosmologyInputError(str(exc)) from exc
    funcs, alpha_B0 = nmy.tables(model)
    for name in ('w0_fld', 'wa_fld', 'cs2_fld', 'use_ppf', 'fluid_equation_of_state'):
        params.pop(name, None)
    params.update(Omega_Lambda=0., Omega_fld=0., Omega_smg=-1., gravity_model='stable_params', expansion_model='rho_de', expansion_smg=0.5,
                  lna_smg=funcs['x'], Delta_M2=funcs['Delta_M2'], D_kin=funcs['D_kin'], cs2=funcs['cs2'],
                  lna_de=funcs['x'], de_evo=funcs['rho_de'], parameters_smg=alpha_B0)
    for name, value in NONMINIMAL_YUKAWA_SETTINGS.items():
        params.setdefault(name, value)
    self._nonminimal_yukawa = dict(a_t0=a_t0, kappa0=kappa0, cosmo=cosmo, alpha_t0=float(model['T'][-1]), kstar0=float(model['kstar'][-1]),
                                   alpha_B0=alpha_B0, steps=len(model['steps']), residual=float(model['residual']), model=model)
    return params


def _assemble_sbss_params(self, params):
    r"""
    Softly Broken Shift Symmetric gravity (arXiv:2611.07035), ``gravity_model='sbss'``: lay the scalar inputs
    (:data:`_sbss_input_names`) over mochi_class' ``parameters_smg = [n, r, u_ref (, f_ini (, amp))]``.

    - ``n_sbss``, ``r_sbss``: entries 0 and 1.
    - The symmetry breaking, one of: ``tu_sbss`` (``u_ref = 1e-7 sinh(tu_sbss)``, mochi_class' own input: the value
      extrapolated to :math:`\Omega_{\rm de} = 10^{-3}` along the radiation-era scaling); ``u_ref_sbss``;
      ``tu_star_sbss``, the value :math:`u` actually has there, for which ``u_ref`` is found by a root search
      on the background (:func:`_sbss_u_ref_of_pivot`: about ten backgrounds, 2 s).
    - The initial braiding fraction, at most one of ``tf_sbss`` (a fraction of the healthy window) and
      ``f_ini_sbss``; neither: mochi_class' default, the value with :math:`c_s^2 = 1`.

    A name given alongside ``parameters_smg`` overrides that entry. The scalar is all of the dark energy:
    ``Omega_Lambda = 0``, ``Omega_fld = 0`` and ``Omega_smg = -1`` (found by shooting) are set unless given; the
    fluid keys are dropped; ``expansion_model`` may be left out or be ``'sbss'`` (the scalar's own expansion, the
    only one this theory has), and any other value is refused.
    The model inputs are kept in ``self._sbss`` for the derived quantities (:meth:`Background.sbss_pivot`).
    """
    given = {name: params.pop(name) for name in _sbss_input_names if name in params}
    # A covariant theory has no expansion_model in mochi_class: the scalar is the dark energy. For a caller that
    # names the expansion of every model, expansion_model='sbss' says just that; anything else is refused.
    expansion_model = params.pop('expansion_model', None)
    if expansion_model is not None and str(expansion_model).lower() != 'sbss':
        raise CosmologyInputError('gravity_model="sbss" is a covariant theory: the scalar is the dark energy, and the only '
                                  'expansion_model it takes is "sbss" (got {!r})'.format(expansion_model))
    w0, wa = float(self._params.get('w0_fld', -1.)), float(self._params.get('wa_fld', 0.))
    if (w0, wa) != (-1., 0.):
        raise CosmologyInputError('gravity_model="sbss": the dark energy is the scalar, w0_fld = {:g} and wa_fld = {:g} '
                                  'cannot be given'.format(w0, wa))
    for name in ('w0_fld', 'wa_fld', 'cs2_fld', 'use_ppf', 'fluid_equation_of_state', 'expansion_smg'):
        params.pop(name, None)
    for name, value in (('Omega_Lambda', 0.), ('Omega_fld', 0.), ('Omega_smg', -1.)):
        params.setdefault(name, value)

    values = params.get('parameters_smg', None)
    if values is None:
        values = []
    elif isinstance(values, str):
        values = [float(v) for v in values.split(',')]
    else:
        values = [float(v) for v in values]
    if len(values) > 5:
        raise CosmologyInputError('gravity_model="sbss" takes parameters_smg = [n, r, u_ref (, f_ini (, amp))], got {:d} entries'.format(len(values)))

    def entry(index, *names):
        found = [name for name in names if name in given]
        if len(found) > 1:
            raise CosmologyInputError('gravity_model="sbss": give one of {}, not {}'.format(', '.join(names), ' and '.join(found)))
        return found[0] if found else None

    def required(index, name):
        if name in given:
            return float(given[name])
        if len(values) > index:
            return values[index]
        raise CosmologyInputError('gravity_model="sbss": {} (or parameters_smg) is missing'.format(name))

    n, r = required(0, 'n_sbss'), required(1, 'r_sbss')
    if not 0. < n < 0.5:
        raise CosmologyInputError('gravity_model="sbss": n_sbss = {:g}, but 0 < n < 1/2 is required'.format(n))

    # the initial braiding fraction: None is mochi_class' default (c_s^2 = 1 initially)
    name = entry(3, 'tf_sbss', 'f_ini_sbss')
    f_min, f_max = sbss_f_window(n)
    if name == 'tf_sbss':
        tf = float(given[name])
        if not 0. < tf < 1.:
            raise CosmologyInputError('gravity_model="sbss": tf_sbss = {:g} is not in (0, 1), the healthy window of the '
                                      'initial braiding fraction'.format(tf))
        f_ini = f_min + tf * (f_max - f_min)
    elif name == 'f_ini_sbss':
        f_ini = float(given[name])
    else:
        f_ini = values[3] if len(values) > 3 else None
    if f_ini is not None and f_ini <= 0.:
        f_ini = None       # mochi_class' convention for "the default"
    amp = values[4] if len(values) > 4 else None

    def parameters_smg(u_ref):
        toret = [n, r, float(u_ref)]
        if f_ini is not None or amp is not None:
            toret.append(-1. if f_ini is None else f_ini)
        if amp is not None:
            toret.append(amp)
        return toret

    name = entry(2, 'tu_sbss', 'tu_star_sbss', 'u_ref_sbss')
    if name == 'tu_sbss':
        u_ref = float(sbss_u_ref(float(given[name])))
    elif name == 'u_ref_sbss':
        u_ref = float(given[name])
    elif name == 'tu_star_sbss':
        u_ref = _sbss_u_ref_of_pivot(params, parameters_smg, n, float(given[name]))
    elif len(values) > 2:
        u_ref = values[2]
    else:
        raise CosmologyInputError('gravity_model="sbss": tu_sbss, tu_star_sbss or u_ref_sbss (or parameters_smg) is missing')

    params['gravity_model'] = 'sbss'
    params['parameters_smg'] = parameters_smg(u_ref)
    self._sbss = {'n': n, 'r': r, 'u_ref': u_ref, 'tu': float(sbss_tu(u_ref)), 'f_ini': sbss_f_baseline(n) if f_ini is None else f_ini}
    self._sbss['tf'] = (self._sbss['f_ini'] - f_min) / (f_max - f_min)
    return params


def _sbss_u_ref_of_pivot(params, parameters_smg, n, tu_star, tol=1e-9):
    r"""
    The ``u_ref`` of SBSS gravity for which :math:`u = 10^{-7} \sinh(t_\star)` when the dark energy fraction
    first reaches :math:`10^{-3}` (``tu_star``): a root search on ``tu`` with mochi_class' background (and its
    shooting) at each trial. The value reached is below the input (:func:`sbss_pivot`), by a factor that is not
    a constant of the model, so the search starts at ``tu = tu_star`` and brackets upwards.

    ``params`` are the CLASS inputs without the model's own, ``parameters_smg`` a function of ``u_ref`` that
    returns them. Raises :class:`CosmologyComputationError` when no input gives the requested value (no viable
    history, or the reference is never crossed).
    """
    from scipy import optimize
    if tu_star == 0.:
        return 0.
    if tu_star < 0.:
        raise CosmologyInputError('gravity_model="sbss": tu_star_sbss = {:g} must be >= 0'.format(tu_star))

    def tu_star_of(tu):
        u_ref = float(sbss_u_ref(tu))
        trial = dict(params, gravity_model='sbss', parameters_smg=parameters_smg(u_ref), output='')
        trial['output_background_smg'] = max(int(trial.get('output_background_smg', 0)), _output_background_smg)
        try:
            table = mochiclass.Background(mochiclass.ClassEngine(trial)).table()
        except (mochiclass.ClassInputError, mochiclass.ClassComputationError):
            return np.nan
        return sbss_pivot(table, n, u_ref)['tu_star']

    lo, f_lo = tu_star, tu_star_of(tu_star)
    if not np.isfinite(f_lo):
        raise CosmologyComputationError('gravity_model="sbss": no history at tu_sbss = tu_star_sbss = {:g}, where the search '
                                        'for tu_star_sbss starts'.format(tu_star))
    f_lo -= tu_star       # <= 0: the value at the reference is below the input
    if f_lo >= 0.:
        hi, f_hi = lo, f_lo
        lo, f_lo = tu_star - 0.5, tu_star_of(tu_star - 0.5) - tu_star
    else:
        step, hi, f_hi = 0.5, None, np.nan
        for _ in range(12):
            trial = lo + step
            value = tu_star_of(trial) - tu_star
            if not np.isfinite(value):
                step *= 0.5      # no history there: come back towards the last one
                continue
            if value >= 0.:
                hi, f_hi = trial, value
                break
            lo, f_lo = trial, value
        if hi is None:
            raise CosmologyComputationError('gravity_model="sbss": no input gives tu_star_sbss = {:g} (reached {:g} at '
                                            'tu_sbss = {:g}, beyond which no history was found)'.format(tu_star, f_lo + tu_star, lo))
    if not (np.isfinite(f_lo) and f_lo <= 0. <= f_hi):
        raise CosmologyComputationError('gravity_model="sbss": could not bracket tu_star_sbss = {:g}'.format(tu_star))
    tu = optimize.brentq(lambda tu: tu_star_of(tu) - tu_star, lo, hi, xtol=tol, rtol=1e-12)
    return float(sbss_u_ref(tu))


MochiClassEngine._assemble_sbss_params = _assemble_sbss_params
MochiClassEngine._assemble_noslip_endpoint_params = _assemble_noslip_endpoint_params
MochiClassEngine._assemble_nonminimal_yukawa_params = _assemble_nonminimal_yukawa_params


def _flatarray(func):
    """Decorator to make ``func(self, x)`` accept any array shape (and scalars)."""
    from functools import wraps

    @wraps(func)
    def wrapper(self, x, *args, **kwargs):
        x = np.asarray(x, dtype='f8')
        toret = func(self, x.ravel(), *args, **kwargs)
        if x.ndim == 0:
            return toret[0]
        return toret.reshape(x.shape)

    return wrapper


class Background(classy.BaseClassBackground, mochiclass.Background):

    r"""
    Background quantities, including the Horndeski / EFT-of-dark-energy functions
    :math:`h_{1}`, :math:`h_{3}` and :math:`h_{5}` of `arXiv:1902.06978
    <https://arxiv.org/abs/1902.06978>`_ (eqs. 64, 66, 68), which parameterize the
    quasi-static effective Newton constant

    .. math:: Y(k, z) = h_{1} \frac{1 + k^{2} h_{5}}{1 + k^{2} h_{3}}.

    :math:`h_{1}`, :math:`h_{3}` and :math:`h_{5}` are functions of
    :math:`\eta = \ln a = -\ln (1 + z)`, the time variable the underlying splines are
    tabulated in and the one Horndeski / EFT-of-dark-energy codes (e.g. fkptjax) integrate
    in.  :meth:`Y` keeps taking a redshift.

    These require the smg sector to be switched on, e.g.::

        cosmo = AbacusSummit(0, engine='mochiclass', Omega_Lambda=0, Omega_fld=0, Omega_smg=-1,
                             gravity_model='propto_omega', parameters_smg='1., 0.5, 0.3, 0., 1.',
                             expansion_model='wowa', expansion_smg='0.685, -1., 0.')
        cosmo.h1(eta), cosmo.h3(eta), cosmo.h5(eta), cosmo.Y(k, z)

    :meth:`eft_interpolators` packages the source as cubic splines for fkptjax -- by default of the FINITE
    coefficients :math:`h_{1}, D_{0}, N_{3}, N_{5}` of :meth:`_eft_finite_coefficients`, with
    :math:`\mu = h_{1} (D_{0} + N_{5} k^{2}) / (D_{0} + N_{3} k^{2})`, which are smooth where :math:`h_{3}`,
    :math:`h_{5}` have their pole (:math:`\mu^{2} = 0`); :meth:`qs_pole_scale` gives the pole of the
    quasi-static expression that remains.

    For a theory whose scalar is the dark energy (``gravity_model='sbss'``, arXiv:2611.07035) the expansion
    is not that of a :math:`(w_0, w_a)` fluid: :meth:`de_interpolators` tabulates the dark energy for fkptjax,
    and :meth:`sbss_pivot` gives the model's symmetry breaking at its reference epoch. Beware that
    ``growth_factor`` and ``growth_rate`` are CLASS' background growth columns, which solve the growth equation
    of general relativity on this expansion: for a modified-gravity model they are not the growth of the model
    (1 to 3% low in :math:`f` for SBSS gravity). Use the power spectrum, or the growth equation with :meth:`Y`.
    """

    def __init__(self, engine):
        super(Background, self).__init__(engine)
        # Softly Broken Shift Symmetric gravity: the model inputs (n, r, u_ref, f_ini), None for any other model
        self._sbss = getattr(engine, '_sbss', None)
        self._nonminimal_yukawa = getattr(engine, '_nonminimal_yukawa', None)

    @property
    def tabulated_de(self):
        """Whether the dark energy of this cosmology is NOT a :math:`(w_0, w_a)` fluid, so that a code which
        integrates growth on the background (fkptjax) needs it as a table, :meth:`de_interpolators`, in place of
        ``w0_fld``, ``wa_fld``: true for ``gravity_model='sbss'`` and ``'nonminimal_yukawa'``, whose scalar is the
        dark energy (for the latter :math:`\Lambda` to :math:`a_{t0} / \kappa_0^2`: 1% in :math:`w` at the corner of
        its box, :math:`10^{-4}` and less over most of it)."""
        return self._sbss is not None or self._nonminimal_yukawa is not None

    def sbss_pivot(self):
        r"""
        Softly Broken Shift Symmetric gravity (``gravity_model='sbss'``): the symmetry breaking
        :math:`u = d\ln V_g / d\ln a` when the dark energy fraction first reaches :math:`10^{-3}`, with the input
        beside it. See :func:`sbss_pivot`.

        The model has two numbers that can be called ":math:`u` at :math:`\Omega_{\rm de} = 10^{-3}`": the
        engine's input ``u_ref = 1e-7 sinh(tu)`` (``tu_sbss``), extrapolated there along the radiation-era
        scaling, and the value reached, ``u_star = 1e-7 sinh(tu_star)`` (``tu_star_sbss``). Whichever was the
        input, both are returned here, with ``z_star``, and ``n``, ``r``, ``f_ini``, ``tf`` of the model.
        """
        if self._sbss is None:
            raise CosmologyInputError('sbss_pivot is for gravity_model="sbss"')
        if getattr(self, '_sbss_pivot', None) is None:
            self._sbss_pivot = dict(self._sbss, **sbss_pivot(self.table(), self._sbss['n'], self._sbss['u_ref']))
        return dict(self._sbss_pivot)

    def de_interpolators(self, eta=None, xnow=-3.912023):
        r"""
        Tabulate the dark energy of the smg sector on an :math:`\eta = \ln a` grid, in the form fkptjax takes
        for a background that is not CPL (``de_eta_grid``, ``de_lnrho_grid``, ``de_w_grid`` of
        ``fkptjax.ode.ModelDerivatives`` and of its table builders):
        :math:`\ln[\rho_{\rm DE}(a) / \rho_{\rm DE}(1)]` and :math:`w_{\rm DE}(a) = p / \rho` of mochi_class'
        ``rho_smg``, ``p_smg``.

        Needed for a theory whose scalar is the dark energy (``gravity_model='sbss'``): with the best-fitting
        :math:`(w_0, w_a)` in place of its expansion the growth rate is wrong by up to 0.6%, with
        :math:`\Lambda` by 5 to 44%. For a parametrised model on a ``'wowa'`` expansion the table reproduces
        the CPL formulas fkptjax already has.

        Parameters
        ----------
        eta : array_like, default=None
            :math:`\ln a` nodes, increasing. Default is 512 points on ``[xnow - 0.2, 0]``, the grid of
            :meth:`eft_interpolators`.

        xnow : float, default=-3.912023
            fkptjax's integration start (:math:`z \simeq 49`); only used to build the default grid.

        Returns
        -------
        dict of arrays, to be passed to fkptjax as keyword arguments.
        """
        from scipy import interpolate
        if eta is None:
            eta = np.linspace(xnow - 0.2, 0., 512)
        eta = np.asarray(eta, dtype='f8').ravel()
        if self._nonminimal_yukawa is not None:
            # the scalar's density as it was handed to mochi_class (see eft_interpolators)
            from .emulators import nonminimal_yukawa as nmy
            return nmy.de_interpolators(self._nonminimal_yukawa['model'], eta=eta)
        table = self.table()
        names = table.dtype.names or ()
        for name in ('(.)rho_smg', '(.)p_smg'):
            if name not in names:
                raise CosmologyInputError('mochi_class did not output "{}"; de_interpolators requires the smg sector, '
                                          'i.e. one of {} among the engine parameters'.format(name, _smg_parameters))
        lna = -np.log1p(table['z'])
        order = np.argsort(lna)
        lna, rho, p = lna[order], table['(.)rho_smg'][order], table['(.)p_smg'][order]
        if eta[0] < lna[0] or eta[-1] > lna[-1] + 1e-12:
            raise CosmologyInputError('de_interpolators: eta in [{:.4g}, {:.4g}] is outside the background table'.format(eta[0], eta[-1]))
        if not np.all(rho > 0.):
            raise CosmologyComputationError('de_interpolators: the dark energy density of the smg sector is not positive everywhere')
        eta_in = np.minimum(eta, lna[-1])
        lnrho = interpolate.CubicSpline(lna, np.log(rho / rho[-1]))(eta_in)
        w = interpolate.CubicSpline(lna, p / rho)(eta_in)
        return {'de_eta_grid': eta, 'de_lnrho_grid': lnrho, 'de_w_grid': w}

    def _eft_of_de(self):
        r"""
        Return dict of cubic splines, as a function of :math:`\ln a`, of the background
        quantities entering eqs. (62) - (69) of arXiv:1902.06978.

        All ingredients are taken directly from the mochi_class background table, so no
        finite differencing of the alpha-functions is involved. Using primes for
        :math:`d / d\ln a`, the required identities are:

        - :math:`\xi \equiv H^{\prime} / H = -\frac{3}{2} (\rho_\mathrm{tot} + p_\mathrm{tot}) / H^{2}`
        - :math:`\alpha_{2}` (eq. 63) is mochi_class' ``lambda_2``, and mochi_class'
          ``cs2num`` :math:`= (2 - \alpha_{B}) \alpha_{1} / 2 + \alpha_{2}` is exactly
          the numerator of :math:`h_{3}`;
        - :math:`2 \xi^{2} + \xi^{\prime} + \xi (3 + \alpha_{M}) = \xi \alpha_{M} - \frac{3}{2} p_\mathrm{tot}^{\prime} / H^{2}`,
          which removes the need for :math:`\xi^{\prime}` (hence :math:`H^{\prime\prime}`) in :math:`\mu^{2}` (eq. 69).
          The :math:`3/2` (rather than :math:`1/2`) is CLASS' ``(.)`` convention: the table stores
          :math:`8 \pi G p / 3`.  Note :math:`p_\mathrm{tot}^{\prime}` must include the smg fluid;
          see the comment on ``dp_over_H2`` below.
        """
        if getattr(self, '_eft_of_de_splines', None) is None:
            from scipy import interpolate

            table = self.table()
            names = table.dtype.names or ()
            for name in ('braiding_smg', 'cs2num', '(.)p_smg_prime'):
                if name not in names:
                    raise CosmologyInputError('mochi_class did not output "{}"; h1 / h3 / h5 require the smg sector, '
                                              'i.e. one of {} among the engine parameters'.format(name, _smg_parameters))
            z = table['z']
            a = 1. / (1. + z)
            H = table['H [1/Mpc]']  # H / c, in 1 / Mpc
            H2 = H**2
            di = {'M2': table['M*^2_smg'],
                  'alpha_B': table['braiding_smg'],
                  'alpha_M': table['Mpl_running_smg'],
                  'alpha_T': table['tensor_excess_smg'],
                  'cs2num': table['cs2num'],
                  # xi = H' / H
                  'xi': -1.5 * (table['(.)rho_tot'] + table['(.)p_tot']) / H2,
                  # p_tot' / H^2, with ' = d / dln a and (.)p_tot_prime = dp_tot / dtau.
                  # mochi_class' (.)p_tot_prime EXCLUDES the smg fluid: background_functions()
                  # accumulates dp_dloga species by species (source/background.c, l. 432 - 568)
                  # and the smg correction is commented out at source/background.c:2517, with
                  # the note "Never used anywhere in hiclass, because here only matter
                  # contributions without smg are considered in dp_dlna". The missing piece is
                  # tabulated separately as (.)p_smg_prime, in the same d / dtau convention
                  # (factor = a * H in gravity_smg/background_smg.c:2406), and mochi_class' own
                  # mu_p uses exactly this sum (background_smg.c:1249).
                  #
                  # It vanishes identically for w = -1, which is why h3 / h5 were right there
                  # and 50%-level wrong for any w != -1; with the term restored they match the
                  # 'heftcamb' engine to ~5e-3 % (see Projects/DESI/DESI-DR2-MG/FullShape/
                  # h1h3h5_HEFTCAMB_vs_mochiclass_v2.ipynb).
                  'dp_over_H2': (table['(.)p_tot_prime'] + table['(.)p_smg_prime']) / (a * H) / H2,
                  # a H / c, in h / Mpc
                  'aH': a * H / self.h}
            loga = np.log(a)
            argsort = np.argsort(loga)  # the table is tabulated in increasing ln(a), but let's be safe
            loga = loga[argsort]
            self._eft_of_de_splines = {name: interpolate.CubicSpline(loga, value[argsort], extrapolate=False)
                                       for name, value in di.items()}
        return self._eft_of_de_splines

    def _eft_of_de_at_eta(self, eta):
        r"""Evaluate :meth:`_eft_of_de` at :math:`\eta = \ln a`, and add the derived alpha_1, alpha_2, mu^2."""
        toret = {name: spline(eta) for name, spline in self._eft_of_de().items()}
        aB, aM, aT = toret['alpha_B'], toret['alpha_M'], toret['alpha_T']
        # eq. 62
        toret['alpha_1'] = alpha_1 = aB + (aB - 2.) * aT + 2. * aM
        # eq. 63, mochi_class' lambda_2 (equivalently, cs2num - (2 - alpha_B) alpha_1 / 2)
        toret['alpha_2'] = alpha_2 = toret['cs2num'] - (2. - aB) * alpha_1 / 2.
        # eq. 69
        toret['mu2'] = -3. * (aB * (toret['xi'] * aM - 1.5 * toret['dp_over_H2']) + toret['xi'] * alpha_2)
        return toret

    @_flatarray
    def h1(self, eta):
        r"""
        :math:`h_{1} = (1 + \alpha_{T}) / M_{\ast}^{2}`, eq. 64 of arXiv:1902.06978, unitless,
        as a function of :math:`\eta = \ln a`.
        """
        bg = self._eft_of_de_at_eta(eta)
        return (1. + bg['alpha_T']) / bg['M2']

    @staticmethod
    def _over_mu2(numerator, bg):
        r"""
        ``numerator / (a^2 H^2 mu^2)``, with the general-relativity limit taken where :math:`\mu^{2}` vanishes.

        :math:`\mu^{2}` (eq. 69) is identically zero only when :math:`\alpha_{B} = 0` and :math:`\xi \alpha_{2} = 0`,
        i.e. for a model with no braiding on a :math:`w = -1` background (there the :math:`c_{s}^{2}` numerator,
        :math:`\alpha_{1}` and :math:`\alpha_{2}` vanish too): exact GR, e.g. ``propto_omega`` with
        :math:`c_{B} = c_{M} = c_{T} = 0` on :math:`w_{0} = -1, w_{a} = 0`. Both :math:`h_{3}` and :math:`h_{5}`
        are then :math:`0 / 0`, while their true limit (approached e.g. as :math:`c_{B} \to 0`) is
        :math:`h_{3}, h_{5} \to \infty` with :math:`h_{5} / h_{3} \to 1`, so that
        :math:`\mu(k) = h_{1} (1 + k^{2} h_{5}) / (1 + k^{2} h_{3}) \to h_{1}` at every :math:`k`.
        Returning :math:`h_{3} = h_{5} = 0` gives that same :math:`\mu = h_{1}` exactly, and is what
        HEFTCAMB's cancellation-free one-loop kernels return at the same point (see ``heftcamb.Background``),
        so the two engines agree there. Without this the emulator / sampler could not include the GR point:
        :meth:`eft_interpolators` refuses non-finite values.

        Only an exact zero is treated: a :math:`\mu^{2}` crossing zero at some :math:`\eta` (a pole of
        :math:`h_{3}`, :math:`h_{5}`, e.g. the Brans-Dicke test model) is a genuine feature of the model and is
        left as is, so that :meth:`eft_interpolators` can still warn about it.
        """
        mu2 = bg['mu2']
        with np.errstate(divide='ignore', invalid='ignore'):
            toret = numerator / (bg['aH']**2 * mu2)
        return np.where(mu2 == 0., 0., toret)

    @_flatarray
    def h3(self, eta):
        r"""
        :math:`h_{3} = \left[(2 - \alpha_{B}) \alpha_{1} + 2 \alpha_{2}\right] / (2 a^{2} H^{2} \mu^{2})`,
        eq. 66 of arXiv:1902.06978, in :math:`(\mathrm{Mpc}/h)^{2}` (i.e. for :math:`k` in :math:`h/\mathrm{Mpc}`),
        as a function of :math:`\eta = \ln a`. Zero where :math:`\mu^{2}` vanishes identically (exact GR),
        see :meth:`_over_mu2`.
        """
        bg = self._eft_of_de_at_eta(eta)
        return self._over_mu2(bg['cs2num'], bg)

    @_flatarray
    def h5(self, eta):
        r"""
        :math:`h_{5} = \left[\frac{1 + \alpha_{M}}{1 + \alpha_{T}} \alpha_{1} + \alpha_{2}\right] / (a^{2} H^{2} \mu^{2})`,
        eq. 68 of arXiv:1902.06978, in :math:`(\mathrm{Mpc}/h)^{2}` (i.e. for :math:`k` in :math:`h/\mathrm{Mpc}`),
        as a function of :math:`\eta = \ln a`. Zero where :math:`\mu^{2}` vanishes identically (exact GR),
        see :meth:`_over_mu2`.
        """
        bg = self._eft_of_de_at_eta(eta)
        numerator = (1. + bg['alpha_M']) / (1. + bg['alpha_T']) * bg['alpha_1'] + bg['alpha_2']
        return self._over_mu2(numerator, bg)

    def _eft_finite_coefficients(self, eta, noslip=None):
        r"""
        The FINITE background coefficients of the quasi-static source, at :math:`\eta = \ln a`.

        Dividing numerator and denominator of :math:`\mu(k, \eta) = h_{1} (1 + k^{2} h_{5}) / (1 + k^{2} h_{3})`
        by the common denominator :math:`a^{2} H^{2} \mu^{2}` of :math:`h_{3}` and :math:`h_{5}` gives

        .. math:: \mu(k, \eta) = h_{1}\,\frac{D_{0} + N_{5} k^{2}}{D_{0} + N_{3} k^{2}},\qquad
                  D_{0} = a^{2} H^{2} \mu^{2},\quad N_{3} = c_{s}^{2}{\rm num},\quad
                  N_{5} = \frac{1 + \alpha_{M}}{1 + \alpha_{T}}\,\alpha_{1} + \alpha_{2}

        (:math:`N_{3}`, :math:`N_{5}` are the numerators of eqs. 66 and 68 of arXiv:1902.06978, :math:`D_{0}`
        their denominator). All four are smooth functions of :math:`\eta` through :math:`\mu^{2} = 0`, where
        :math:`h_{3}` and :math:`h_{5}` themselves have a pole that no spline of them represents (the pipeline's
        512-node splines were wrong by order one over a range of times around the crossing, and biased fkptjax's
        kernel constants by :math:`10^{-4}` to :math:`10^{-1}`; the finite representation reproduces the exact
        source to :math:`10^{-7}` on the same nodes -- `QSPole/2_fix_and_validation.ipynb`, 2026-10-19). This is
        the handoff form :math:`\mu = M_{\ast}^{-2} [m^{2} + (c_{s}^{2}{\rm num} + \beta^{2}/2) x^{2}] / [m^{2}
        + c_{s}^{2}{\rm num}\, x^{2}]`, :math:`x = k / aH`, written for general :math:`\alpha_{T}`.

        What remains is the pole of the quasi-static EXPRESSION itself, at :math:`k_{\rm pole}(\eta) = a H
        \sqrt{-\mu^{2} / c_{s}^{2}{\rm num}}` where :math:`\mu^{2} < 0` (:meth:`qs_pole_scale`): the
        approximation failing, not a feature of the theory, and what the pipeline's gate bounds
        (``cosmoprimo.emulators.mochiclass`` ``qs_pole``).

        No-slip (:math:`\alpha_{B} = -2 \alpha_{M}`, :math:`\alpha_{T} = 0`, hence :math:`\alpha_{1} = 0`) has
        :math:`N_{5} = N_{3}` and :math:`\mu = h_{1}` at every :math:`k`, pole or not. The cancellation is exact
        in floating point (:math:`\alpha_{B} = -2 \alpha_{M}` to the last bit, splines included, since scaling by
        a power of two commutes with every rounding), and it is made explicit here: where :math:`\alpha_{1}` is
        an exact zero on the whole grid, ``N5`` IS ``N3`` (the same array), so that a consumer testing
        ``N5 == N3`` takes the analytic branch :math:`\mu = h_{1}` instead of forming a ratio -- which is also
        what the exact-GR point needs, where :math:`D_{0} = N_{3} = N_{5} = 0`. ``noslip`` forces (``True``) or
        forbids (``False``) that identification; ``None`` detects it.

        Returns a dict of arrays of ``eta``'s shape: ``h1`` (unitless), ``D0`` (:math:`(h/{\rm Mpc})^{2}`),
        ``N3``, ``N5`` (unitless, so :math:`k` in :math:`h/{\rm Mpc}`), plus ``alpha_1``, ``mu2``, ``cs2num``,
        ``aH`` (:math:`h/{\rm Mpc}`) for diagnostics and the ``noslip`` flag.
        """
        eta = np.asarray(eta, dtype='f8')
        bg = self._eft_of_de_at_eta(eta.ravel())
        alpha_1, aH, mu2 = bg['alpha_1'], bg['aH'], bg['mu2']
        N3 = np.asarray(bg['cs2num'], dtype='f8')
        N5 = (1. + bg['alpha_M']) / (1. + bg['alpha_T']) * alpha_1 + bg['alpha_2']
        if noslip is None:
            noslip = bool(np.all(alpha_1 == 0.))
        if noslip:
            N5 = N3
        toret = {'h1': (1. + bg['alpha_T']) / bg['M2'], 'D0': aH**2 * mu2, 'N3': N3, 'N5': N5,
                 'alpha_1': alpha_1, 'mu2': mu2, 'cs2num': N3, 'aH': aH}
        return {name: np.asarray(value, dtype='f8').reshape(eta.shape) for name, value in toret.items()} | {'noslip': bool(noslip)}

    def qs_pole_scale(self, eta):
        r"""
        :math:`k_{\rm pole}(\eta) = a H \sqrt{\max(-\mu^{2}, 0) / c_{s}^{2}{\rm num}}` in :math:`h/{\rm Mpc}`:
        where the quasi-static source :math:`\mu(k, \eta)` of :meth:`_eft_finite_coefficients` has its pole
        (zero where :math:`\mu^{2} \geq 0`, and identically zero for no-slip, where the pole cancels). Its
        maximum over fkptjax's integration range is the pipeline's pole-scale criterion.
        """
        c = self._eft_finite_coefficients(eta)
        if c['noslip']:
            return np.zeros_like(c['mu2'])
        with np.errstate(divide='ignore', invalid='ignore'):
            kp = c['aH'] * np.sqrt(np.maximum(-c['mu2'], 0.) / c['cs2num'])
        return np.where(c['mu2'] >= 0., 0., kp)

    def eft_interpolators(self, eta=None, xnow=-3.912023, extrapolate=True, rtol=1e-3, representation='finite', noslip=None):
        r"""
        Tabulate the quasi-static source on an :math:`\eta = \ln a` grid and return standalone cubic splines,
        ready to be passed to fkptjax (``FKPTJAXPTSpectrum2Poles(model='HDKI', mg_variant='EFT_DE',
        mg_params_override=...)``).

        The exact functions are expensive per call, and fkptjax evaluates :math:`\mu(k, \eta)` inside its ODE
        right-hand side, at every solver substep and every kernel :math:`(k, p)` pair, so it wants one cheap
        spline per tabulated function.

        Parameters
        ----------
        eta : array_like, default=None
            :math:`\ln a` nodes. Default is 512 points on ``[xnow - 0.2, 0]``.

        xnow : float, default=-3.912023
            fkptjax's integration start (:math:`z \simeq 49`); only used to build the default grid.

        extrapolate : bool, default=True
            Passed to :class:`scipy.interpolate.CubicSpline`; fkptjax probes marginally outside the grid
            (down to :math:`\eta = -4`).

        rtol : float, default=1e-3
            The splines are compared to the exact functions at the grid midpoints, and a warning is emitted
            if they differ by more than ``rtol`` (relative to the local value, with a floor at ``1e-3`` of the
            function's maximum so zero crossings do not trigger it). ``None`` skips the check.

        representation : str, default='finite'
            ``'finite'``: the finite coefficients of :meth:`_eft_finite_coefficients`, :math:`h_{1}`,
            :math:`D_{0}`, :math:`N_{3}`, :math:`N_{5}`, from which fkptjax forms
            :math:`\mu = h_{1} (D_{0} + N_{5} k^{2}) / (D_{0} + N_{3} k^{2})`; smooth through
            :math:`\mu^{2} = 0` (the default since 2026-10-22). ``'h'``: the former :math:`h_{1}`,
            :math:`h_{3}`, :math:`h_{5}` splines, which go through a pole where :math:`\mu^{2}` crosses zero
            and are then wrong around it (kept for comparisons; not an fkptjax input any more).

        noslip : bool, default=None
            ``'finite'`` only: force / forbid / detect (``None``) the no-slip identification
            :math:`N_{5} = N_{3}`, see :meth:`_eft_finite_coefficients`.

        Returns
        -------
        interpolators : dict
            ``'finite'``: ``{'eftde_h1_interp', 'eftde_d0_interp', 'eftde_n3_interp', 'eftde_n5_interp'}``
            (:math:`D_{0}` in :math:`(h/\mathrm{Mpc})^{2}`, the rest unitless), keyed as fkptjax expects;
            ``'h'``: ``{'h1', 'h3', 'h5'}`` (:math:`h_{3}`, :math:`h_{5}` in :math:`(\mathrm{Mpc}/h)^{2}`), for
            diagnostics -- fkptjax takes them through ``fkptjax.ode.eftde_source_from_h(**...)`` only.

        Raises
        ------
        CosmologyComputationError
            If any tabulated function is not finite on the grid, which would otherwise silently propagate
            NaNs into fkptjax's ODE tables.
        """
        import warnings
        from scipy.interpolate import CubicSpline
        if eta is None:
            eta = np.linspace(xnow - 0.2, 0., 512)
        eta = np.unique(np.asarray(eta, dtype='f8').ravel())  # sorted, strictly increasing
        if eta.size < 2:
            raise ValueError('eta grid must contain at least 2 distinct points, got {:d}'.format(eta.size))
        if self._nonminimal_yukawa is not None and representation == 'finite':
            # The non-minimal Yukawa model's source is its design, in closed form: h1 = 1 / M_*^2, D0 = k_star^2, N3 = 1,
            # N5 = 1 + alpha_t (cosmoprimo.emulators.nonminimal_yukawa, from the history this engine was given). The
            # table of mochi_class gives the same mu(k, a) (to 4e-6 where mu - 1 is 0.14, 2.5e-4 where it is 5.9), but
            # as D0, N3, N5 each times c_s^2 D_kin, which is proportional to a_t0 / kappa0^4: next to a_t0 = 0 the three
            # are ratios of numbers at mochi_class' round-off (3% scatter at a_t0 = 1e-6), and a pt emulator that fits
            # the source over the box (the bispectrum's per-triangle kernels read it) needs it smooth to the wall.
            from .emulators import nonminimal_yukawa as nmy
            values = nmy.eft_finite_coefficients(self._nonminimal_yukawa['model'], eta)
            names = {'h1': 'eftde_h1_interp', 'D0': 'eftde_d0_interp', 'N3': 'eftde_n3_interp', 'N5': 'eftde_n5_interp'}
            return {key: CubicSpline(eta, values[name], extrapolate=extrapolate) for name, key in names.items()}
        midpoints = (eta[1:] + eta[:-1]) / 2.
        if representation == 'finite':
            names = {'h1': 'eftde_h1_interp', 'D0': 'eftde_d0_interp', 'N3': 'eftde_n3_interp', 'N5': 'eftde_n5_interp'}
            values = self._eft_finite_coefficients(eta, noslip=noslip)
            exact = self._eft_finite_coefficients(midpoints, noslip=values['noslip']) if rtol is not None else None
        elif representation == 'h':
            names = {name: name for name in ('h1', 'h3', 'h5')}
            values = {name: np.asarray(getattr(self, name)(eta), dtype='f8') for name in names}
            exact = {name: np.asarray(getattr(self, name)(midpoints), dtype='f8') for name in names} if rtol is not None else None
        else:
            raise ValueError("representation must be 'finite' or 'h', got {!r}".format(representation))
        toret = {}
        for name, key in names.items():
            value = values[name]
            finite = np.isfinite(value)
            if not np.all(finite):
                bad = eta[~finite]
                raise CosmologyComputationError('{}(eta) is not finite at {:d} of {:d} nodes, for eta in [{:.4f}, {:.4f}] '
                                                '(z in [{:.3f}, {:.3f}]); check the smg / EFT parameters or the eta grid'.format(
                                                name, bad.size, eta.size, bad.min(), bad.max(), np.expm1(-bad.max()), np.expm1(-bad.min())))
            if representation == 'finite' and name == 'N5' and values['noslip']:
                # the no-slip identification N5 = N3, bit for bit: the SAME spline object
                toret[key] = toret[names['N3']]
                continue
            spline = CubicSpline(eta, value, extrapolate=extrapolate)
            if representation == 'finite' and values['noslip'] and name != 'h1':
                # no-slip: mu = h1 whatever D0, N3 are (N5 == N3); their accuracy is immaterial
                toret[key] = spline
                continue
            # max |values| == 0 is the GR limit (h3 = h5 = 0, or D0 = N3 = N5 = 0, identically): the spline is
            # exact and the relative error below would be 0 / 0, so there is nothing to check
            if exact is not None and np.max(np.abs(value)) > 0.:
                # 'h': relative to the local value (with a floor), which is what catches a spline through
                # the pole of h3 / h5. 'finite': relative to the function's own scale -- D0 crosses zero
                # by construction where m_QS^2 does, and a local relative error there says nothing about
                # mu (the 1e-3 floor fired on a smooth D0 at 3e-6 of its maximum, 2026-10-22).
                if representation == 'finite':
                    scale = np.max(np.abs(value))
                else:
                    scale = np.maximum(np.abs(exact[name]), 1e-3 * np.max(np.abs(value)))
                error = np.abs(spline(midpoints) - exact[name]) / scale
                if np.any(error > rtol):
                    imax = np.argmax(error)
                    warnings.warn('{}(eta) spline is off by {:.1e} (> rtol = {:.1e}) at eta = {:.3f} (z = {:.3f}): '
                                  'the grid is too coarse there{}; refine eta or check the model'.format(
                                  name, error[imax], rtol, midpoints[imax], np.expm1(-midpoints[imax]),
                                  ', e.g. near a pole of h3 / h5' if representation == 'h' else ''))
            toret[key] = spline
        return toret

    def Y(self, k, z):
        r"""
        Quasi-static effective Newton constant :math:`Y = h_{1} (1 + k^{2} h_{5}) / (1 + k^{2} h_{3})`,
        eq. 24 of arXiv:1902.06978, unitless.

        Parameters
        ----------
        k : array_like
            Wavenumbers, in :math:`h/\mathrm{Mpc}`.

        z : array_like
            Redshifts.  Note :meth:`h1`, :meth:`h3` and :meth:`h5` themselves take
            :math:`\eta = \ln a`; the conversion is done here.

        Returns
        -------
        Y : array
            Array of shape ``(k.shape, z.shape)``.
        """
        k, z = np.asarray(k, dtype='f8'), np.asarray(z, dtype='f8')
        k2 = k.reshape(k.shape + (1,) * z.ndim)**2
        eta = -np.log(1. + z)
        return self.h1(eta) * (1. + k2 * self.h5(eta)) / (1. + k2 * self.h3(eta))


class Thermodynamics(classy.BaseClassThermodynamics, mochiclass.Thermodynamics):

    """Your modifications, if any."""


class Primordial(classy.BaseClassPrimordial, mochiclass.Primordial):

     """Your modifications, if any."""


class Perturbations(classy.BaseClassPerturbations, mochiclass.Perturbations):

     """Your modifications, if any."""


class Transfer(classy.BaseClassTransfer, mochiclass.Transfer):

     """Your modifications, if any."""


class Harmonic(classy.BaseClassHarmonic, mochiclass.Harmonic):
     """Your modifications, if any."""


class Fourier(classy.BaseClassFourier, mochiclass.Fourier):
     """Your modifications, if any."""

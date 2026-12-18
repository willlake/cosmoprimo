"""No Slip gravity in its endpoint form (`cosmoprimo.emulators.noslip_endpoint`): the properties the model is defined
by. No Boltzmann code is run."""

import numpy as np
import pytest

jax = pytest.importorskip('jax')

from cosmoprimo.emulators import noslip_endpoint as nse


COSMO = dict(h=0.68, omega_b=0.0224, omega_cdm=0.119, N_ur=3.044 - 1.0132)
BACKGROUND = dict(w0=-0.9, wa=-0.4)
ETA = np.linspace(np.log(1e-3), 0., 60)


def test_endpoints():
    # u = ln(M_*^2 / M_Pl^2) is lnM2_0 today and zero early, on either side of GR
    for lnM2_0 in (-0.45, -0.06, 0., 1.):
        s = nse.solve(lnM2_0, eta=ETA, **BACKGROUND, **COSMO)
        assert bool(s['history'])
        assert abs(float(s['u'][-1]) - lnM2_0) < 1e-12
        assert abs(float(s['miss'])) < nse.MISS_MAX


def test_gradient_margin():
    # (alpha_K + 6 alpha_M^2) c_s^2 = alpha_K Omega_DE, hence 0 < c_s^2 <= Omega_DE at every time
    for alpha_K in (0.003, 0.01, 0.1):
        s = nse.solve(-0.2, alpha_K=alpha_K, eta=ETA, w0=-0.7, wa=-1., **COSMO)
        alpha_M, cs2, Omega_de = (np.asarray(s[name]) for name in ('alpha_M', 'cs2', 'Omega_de'))
        assert np.allclose((alpha_K + 6. * alpha_M**2) * cs2, alpha_K * Omega_de, rtol=1e-12, atol=0.)
        assert np.all(cs2 > 0.) and np.all(cs2 <= Omega_de * (1. + 1e-12))


def test_gr_point():
    # w = -1 + alpha_K / 3 with lnM2_0 = 0: the source vanishes and the model is GR
    for alpha_K in (0.01, 0.1):
        s = nse.solve(0., alpha_K=alpha_K, eta=ETA, w0=-1. + alpha_K / 3., wa=0., **COSMO)
        assert np.max(np.abs(np.asarray(s['u']))) < 1e-12
        assert np.max(np.abs(np.asarray(s['alpha_M']))) < 1e-12


def test_table_is_no_slip():
    table = np.asarray(nse.alphas_table(-0.06, **BACKGROUND, **COSMO))
    lna, alpha_K, alpha_B, alpha_M, alpha_T = table.T
    assert np.all(np.diff(lna) > 0.) and lna[-1] == 0.
    assert np.array_equal(alpha_B, -2. * alpha_M)
    assert np.all(alpha_T == 0.) and np.all(alpha_K == nse.ALPHA_K_DEFAULT)


def test_gate():
    # the braiding limit of mochi_class at the corner of the production box where it is reached first
    corner = dict(h=0.5, omega_b=0.025, omega_cdm=0.18, w0=-1.6, wa=-3., N_ur=COSMO['N_ur'])
    assert bool(nse.stable(-0.45, **corner))
    assert not bool(nse.stable(-0.5, **corner))
    assert bool(nse.stable(1., **BACKGROUND, **COSMO))
    assert not bool(nse.stable(0., alpha_K=0., **BACKGROUND, **COSMO))


def test_traces():
    eta = np.array([np.log(0.6)])

    def u(lnM2_0, w0):
        return nse.solve(lnM2_0, eta=eta, w0=w0, wa=-0.4, **COSMO)['u'][0]

    grad = jax.jit(jax.grad(u, argnums=(0, 1)))(-0.06, -0.9)
    eps = 1e-5
    numerical = ((u(-0.06 + eps, -0.9) - u(-0.06 - eps, -0.9)) / (2. * eps), (u(-0.06, -0.9 + eps) - u(-0.06, -0.9 - eps)) / (2. * eps))
    assert np.allclose(np.asarray(grad), np.asarray(numerical), rtol=1e-6, atol=1e-9)


def test_growth():
    # the closed-form growth relative to GR: 1 at the GR point and early, above 1 for a lighter Planck mass today
    z = np.array([0., 0.5, 2., 30., 2000.])      # the last one before A_GROWTH, where the two start equal
    ratio_D, ratio_f = nse.growth(z, 0., alpha_K=0.01, w0=-1. + 0.01 / 3., wa=0., **COSMO)
    assert np.allclose(np.asarray(ratio_D), 1., rtol=0., atol=1e-12) and np.allclose(np.asarray(ratio_f), 1., rtol=0., atol=1e-12)
    ratio_D, ratio_f = (np.asarray(value) for value in nse.growth(z, -0.3, **BACKGROUND, **COSMO))
    assert np.all(np.diff(ratio_D) < 0.) and ratio_D[0] > 1.02 and abs(ratio_D[-1] - 1.) < 1e-12 and abs(ratio_D[-2] - 1.) < 1e-4
    assert ratio_f[0] > 1.05 and abs(ratio_f[-1] - 1.) < 1e-12
    weaker = np.asarray(nse.growth(z, 0.5, **BACKGROUND, **COSMO)[0])
    assert weaker[0] < 0.98
    # the inputs broadcast, z last; 1 where no history is found
    many = nse.growth(z, np.array([-0.3, 0., 0.5]), **BACKGROUND, **COSMO)[0]
    assert np.shape(many) == (3, 5) and np.allclose(np.asarray(many)[0], ratio_D)
    none = nse.growth(z, 0., h=0.9, omega_b=0.02, omega_cdm=0.08, w0=0.5, wa=-0.8001, N_ur=COSMO['N_ur'])
    assert np.all(np.asarray(none[0]) == 1.) and np.all(np.asarray(none[1]) == 1.)


def test_growth_option():
    # the emulators' `growth` option: its stored form, and the ratios it gives at a point against the module
    from cosmoprimo.emulators import cosmology

    spec = cosmology._growth_spec({'model': 'noslip_endpoint', 'alpha_K': 0.01, 'lnM2_0': 0.})
    assert spec == cosmology._growth_spec(spec) and cosmology._growth_spec(None) is None
    assert cosmology._growth_spec('noslip_endpoint') == '{"model": "noslip_endpoint"}'
    with pytest.raises(ValueError):
        cosmology._growth_spec('hill_valley')
    cosmo = {'h': COSMO['h'], 'Omega_b': COSMO['omega_b'] / COSMO['h']**2, 'Omega_cdm': COSMO['omega_cdm'] / COSMO['h']**2, 'w0_fld': -0.9, 'wa_fld': -0.4,
             'N_ur': COSMO['N_ur'], 'm_ncdm': [0.06], 'T_cmb': 2.7255}
    ratios = cosmology._modified_growth(spec, cosmo, lambda name, default=None: {'lnM2_0': -0.3}.get(name, default))
    z = np.array([0., 0.3, 1.2, 3., 50.])
    ratio_D, ratio_f = nse.growth(z, -0.3, alpha_K=0.01, m_ncdm=0.06, **BACKGROUND, **COSMO)
    assert np.allclose(np.asarray(ratios(z)[0]), np.asarray(ratio_D), rtol=1e-4, atol=0.)
    assert np.allclose(np.asarray(ratios(z)[1]), np.asarray(ratio_f), rtol=1e-4, atol=0.)
    # the divisor of a density and of a velocity spectrum carries the ratios as it carries the GR growth
    class Background:
        growth_factor = staticmethod(lambda z, znorm=0.: 1. / (1. + np.asarray(z)))
        growth_rate = staticmethod(lambda z: 0.8 + 0. * np.asarray(z))
    plain = np.asarray(cosmology._growth_factor_sq(Background, ('theta_cb', 'theta_cb'))(z))
    modified = np.asarray(cosmology._growth_factor_sq(Background, ('theta_cb', 'theta_cb'), modified=ratios)(z))
    assert np.allclose(modified / plain, np.asarray(ratios(z)[0])**2 * np.asarray(ratios(z)[1])**2, rtol=1e-12, atol=0.)
    assert cosmology._modified_growth(None, cosmo, None) is None

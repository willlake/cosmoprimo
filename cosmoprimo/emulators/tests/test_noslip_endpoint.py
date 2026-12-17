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

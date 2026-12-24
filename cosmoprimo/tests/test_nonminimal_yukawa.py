"""The non-minimal Yukawa model (cosmoprimo.emulators.nonminimal_yukawa, gravity_model='nonminimal_yukawa'): the solve
against the reference values of the model's note and against the leading-order closed forms, convergence where the
note's fixed-point iteration diverges, the source of fkptjax, the box, and the engine's refusals. The run through
mochi_class (the last test) needs the mochi_class binding."""
import numpy as np
import pytest

from cosmoprimo.emulators import nonminimal_yukawa as nmy

# the note's reference model (its Sec. 5.1): a_t0 = 0.2, kappa0 = 150, massless radiation
OM, OR = 0.30988304, 0.000090961457
NOTE = dict(T=0.1380052, Fm1=-1.83905e-5, alpha_M=-1.71099e-5, Q=1.06064e-9, wplus=2.97940e-5, kstar=0.0500346)


def _species():
    return nmy.Species(OM, OR)


def test_reference_model():
    model = nmy.solve(0.2, 150., x=np.linspace(-5.5, 0., 2201), sp=_species())
    for name, ref in NOTE.items():
        assert model[name][-1] == pytest.approx(ref, rel=2e-6), name
    assert model['alpha_B'][-1] == pytest.approx(1.71099096428581370e-05, rel=1e-12)
    assert model['residual'] < 1e-10
    finer = nmy.solve(0.2, 150., x=model['x'], sp=_species(), n=128)
    assert np.allclose(finer['wplus'], model['wplus'], rtol=0., atol=1e-10 * np.abs(model['wplus']).max())
    assert np.allclose(finer['Q'], model['Q'], rtol=1e-9)


@pytest.mark.parametrize('a_t0, kappa0', [(0.2, 150.), (0.05, 500.), (1e-3, 600.), (3., 600.), (10., 600.)])
def test_leading_order(a_t0, kappa0):
    """alpha_M = -9 a_t0 u Omega_m / K, ln M_*^2 = -3 a_t0 u / K, D_kin = 81 a_t0 u Omega_m^2 / 2 K^2,
    1 + w = (3 a_t0 Omega_m / 2K) (1 + 9u): right to a_t0 / kappa0^2 and to the radiation fraction at late times."""
    x = np.linspace(-1.2, 0., 300)
    model = nmy.solve(a_t0, kappa0, x=x, sp=_species())
    K, u, Om = kappa0**2, model['u'], OM * np.exp(-3. * x) / model['E2']
    lead = dict(alpha_M=-9. * a_t0 * u * Om / K, L=-3. * a_t0 * u / K, Q=81. * a_t0 * u * Om**2 / (2. * K**2), wplus=1.5 * a_t0 * Om / K * (1. + 9. * u))
    tolerance = 3e-3 + 30. * a_t0 / K
    for name, value in lead.items():
        assert np.allclose(model[name], value, rtol=tolerance), name
    assert np.all(model['Q'] > 0.) and np.all(model['wplus'] > 0.) and np.all(model['Fm1'] < 0.)


@pytest.mark.parametrize('a_t0, kappa0', [(3., 30.), (2.4, 30.), (1., 30.), (3., 60.), (6., 300.), (1e-6, 30.), (0., 150.)])
def test_converges_over_the_box(a_t0, kappa0):
    """Where the note's fixed-point iteration diverges (a_t0 / kappa0^2 above 2e-4) the Newton solve still converges."""
    model = nmy.solve(a_t0, kappa0, sp=_species())
    assert model['residual'] < 1e-8
    assert np.all(np.isfinite(model['Fm1'])) and np.all(model['Q'] > 0.) and np.all(model['rho_de'] > 0.)
    assert model['a_t0'] == max(a_t0, nmy.A_T0_MIN)
    funcs, alpha_B0 = nmy.tables(model)
    assert alpha_B0 > 0. and np.all(funcs['cs2'] == 1.) and funcs['x'][-1] == 0. and funcs['rho_de'][-1] == pytest.approx(1., abs=1e-12)


def test_source_and_growth():
    model = nmy.solve(1., 150., sp=_species())
    eta = np.linspace(-4.1, 0., 50)
    c = nmy.eft_finite_coefficients(model, eta)
    k = 0.1
    mu = c['h1'] * (c['D0'] + c['N5'] * k**2) / (c['D0'] + c['N3'] * k**2)
    T, ks, L = (np.interp(eta, model['x'], model[name]) for name in ('T', 'kstar', 'L'))
    assert np.allclose(mu, np.exp(-L) * (1. + T * k**2 / (k**2 + ks**2)), rtol=1e-6)
    assert np.all(c['D0'] > 0.) and np.all(c['N3'] == 1.) and np.all(c['N5'] > 1.)        # no pole, at any k and time
    splines = nmy.eft_interpolators(1., 150., h=0.6736, omega_b=0.02237, omega_cdm=0.12)
    assert sorted(splines) == ['eftde_d0_interp', 'eftde_h1_interp', 'eftde_n3_interp', 'eftde_n5_interp']
    both = nmy.fkpt_interpolators(1., 150., h=0.6736, omega_b=0.02237, omega_cdm=0.12)
    assert both['de_lnrho_grid'][-1] == pytest.approx(0., abs=1e-12) and np.all(both['de_w_grid'] > -1.) and np.all(both['de_w_grid'] < -0.999)
    # growth against GR: none far below k_star (to 1e-4: the background's own), more and more above it; none without the force
    D, f = nmy.growth(np.array([1e-3, 0.05, 0.3]), np.array([0.5]), model=model, sp=_species())
    assert D.shape == f.shape == (3, 1)
    assert abs(D[0, 0] - 1.) < 1e-4 and 1.01 < D[1, 0] < D[2, 0] < 1.1 and f[2, 0] > f[1, 0] > 1.01
    D0, f0 = nmy.growth(np.array([0.05]), np.array([0.5]), a_t0=0., kappa0=150., sp=_species())
    assert D0[0, 0] == pytest.approx(1., abs=1e-5) and f0[0, 0] == pytest.approx(1., abs=1e-5)


def test_box():
    a = np.array([0., 2.4, 2.41, 3., 10., 10.01, -1e-3, 1., 1.])
    k = np.array([30., 30., 30., 75., 600., 600., 100., 29.9, 601.])
    expected = [True, True, False, True, True, False, False, False, False]
    assert list(nmy.stable(a, kappa0=k)) == expected
    assert list(nmy.stable(a, lnkappa0=np.log(k))) == expected
    with pytest.raises(TypeError):
        nmy.stable(1.)
    with pytest.raises(TypeError):
        nmy.stable(1., lnkappa0=5., a_t0_frac=0.1)
    # the same box in the fraction of the edge: a rectangle
    frac = a / nmy.a_t0_max(k)
    assert list(nmy.stable(a_t0_frac=frac, kappa0=k)) == expected
    assert list(nmy.stable(a_t0_frac=np.array([0., 0.5, 1., 1.001, -0.01]), lnkappa0=np.log(np.array([30., 100., 600., 300., 300.])))) == [True, True, True, False, False]
    import jax
    jax.config.update('jax_enable_x64', True)
    traced = jax.jit(jax.vmap(lambda a_t0, lnkappa0: nmy.stable(a_t0, lnkappa0=lnkappa0)))(jax.numpy.asarray(a), jax.numpy.log(jax.numpy.asarray(k)))
    assert list(np.asarray(traced)) == expected


def test_engine():
    pytest.importorskip('pyclass.mochiclass')
    from cosmoprimo.fiducial import DESI
    from cosmoprimo.cosmology import CosmologyInputError
    kw = dict(engine='mochiclass', gravity_model='nonminimal_yukawa')
    for bad in (dict(a_t0=0.2), dict(lnkappa0=5.), dict(a_t0=0.2, lnkappa0=5., kappa0=150.), dict(a_t0=-0.1, lnkappa0=5.),
                dict(a_t0=0.2, lnkappa0=5., w0_fld=-0.9), dict(a_t0=0.2, lnkappa0=5., parameters_smg=[1.])):
        with pytest.raises(CosmologyInputError):
            DESI(**kw, **bad).get_background().efunc(0.)
    with pytest.raises(CosmologyInputError):
        DESI(engine='mochiclass', gravity_model='hill_valley', a_t0=0.2, parameters_smg=[0.1, 0., 1., 0.5, 2., 1.], expansion_model='wowa').get_background().efunc(0.)
    with pytest.raises(CosmologyInputError):
        DESI(**kw, a_t0=1., a_t0_frac=0.25, lnkappa0=5.).get_background().efunc(0.)
    # the fraction of the edge is the same model: a_t0 = 0.25 (2 + 150 / 75) = 1
    by_fraction = DESI(**kw, a_t0_frac=0.25, lnkappa0=float(np.log(150.)))
    by_fraction.get_background().efunc(0.)
    assert by_fraction._engine._nonminimal_yukawa['a_t0'] == pytest.approx(1., rel=1e-12)
    cosmo = DESI(**kw, a_t0=1., lnkappa0=float(np.log(150.)))
    gr = DESI(engine='mochiclass')
    ba = cosmo.get_background()
    assert ba.tabulated_de
    z = np.array([0., 0.5, 1., 3.])
    assert np.allclose(ba.efunc(z), gr.get_background().efunc(z), rtol=2e-4)          # LCDM to a_t0 / kappa0^2
    record = cosmo._engine._nonminimal_yukawa
    assert record['kappa0'] == pytest.approx(150.) and 0.6 < record['alpha_t0'] < 0.75 and 0.049 < record['kstar0'] < 0.051
    # the source the engine hands fkptjax is the design (closed form); mochi_class' own table gives the same mu(k, a)
    source = ba.eft_interpolators()
    closed = nmy.eft_interpolators(1., 150., **record['cosmo'])
    eta, k = np.linspace(-3.9, 0., 40), 0.1
    for key in closed:
        assert np.allclose(source[key](eta), closed[key](eta), rtol=1e-12, atol=0.), key
    assert np.all(source['eftde_n3_interp'](eta) == 1.)
    table = ba._eft_finite_coefficients(eta)
    mu_table = table['h1'] * (table['D0'] + table['N5'] * k**2) / (table['D0'] + table['N3'] * k**2)
    mu = source['eftde_h1_interp'](eta) * (source['eftde_d0_interp'](eta) + source['eftde_n5_interp'](eta) * k**2) / (source['eftde_d0_interp'](eta) + k**2)
    assert np.allclose(mu_table, mu, rtol=0., atol=1e-4)
    de = ba.de_interpolators()
    assert de['de_lnrho_grid'][-1] == pytest.approx(0., abs=1e-12) and np.all(de['de_w_grid'] > -1.) and np.all(de['de_w_grid'] < -0.999)
    ratio = cosmo.get_fourier().pk_interpolator(of='delta_cb')(np.array([1e-3, 0.2]), z=0.5) / gr.get_fourier().pk_interpolator(of='delta_cb')(np.array([1e-3, 0.2]), z=0.5)
    assert abs(ratio[0] - 1.) < 0.01 and 1.03 < ratio[1] < 1.3

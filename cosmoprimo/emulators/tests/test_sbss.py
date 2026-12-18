"""The jax solver of SBSS gravity (``cosmoprimo.emulators.sbss``): the gate's verdicts, the history, the
quasi-static source and the map between the two conventions of t_u.

The expected verdicts and numbers below are mochi_class' own (``gravity_model = sbss``, 2026-12-13), so these
tests pin the solver to the code it reproduces without needing ``pyclass.mochiclass``. Produced by
``SBSSGravity/check_sbss_jax.py`` in the DESI-DR2-MG project, which compares the two on 1500 random models
(every verdict reproduced).
"""

import numpy as np

from cosmoprimo.emulators import sbss
from cosmoprimo.emulators import mochiclass as mcs

OMEGA_B = 0.02237
MASSIVE = dict(omega_b=OMEGA_B, m_ncdm=0.06, N_ur=2.0328)
MASSLESS = dict(h=0.6736, omega_b=OMEGA_B, omega_cdm=0.12, N_ur=3.044, m_ncdm=0., deg_ncdm=0.)

#: (n, r, t_u, h, omega_cdm) with one 0.06 eV neutrino -> (mochi_class runs the model, its w0, its t_u at
#: Omega_de = 1e-3 from ``Background.sbss_pivot``)
TRUTH = [((0.095, -9.51, 0.5, 0.652, 0.0937), True, -1.042618, 0.340458),
         ((0.225, 6.78, 1.5, 0.775, 0.1054), True, -1.088514, 1.321562),
         ((0.261, -0.67, 7.22, 0.665, 0.117), True, -1.052169, 7.063701),
         ((0.06, -7.46, 8.28, 0.596, 0.1417), True, -0.409003, 7.812611),
         ((0.102, 4.78, 4.22, 0.813, 0.1327), True, -1.041322, 3.825969),
         ((0.375, -6.09, 8.36, 0.757, 0.092), True, -0.600573, 8.311726),
         ((0.075, -8.76, 4.58, 0.773, 0.0932), True, -1.003942, 4.136803),
         ((0.095, 1.97, 1.7, 0.718, 0.1216), True, -1.043602, 1.331305),
         ((0.179, 6.1, 11.86, 0.72, 0.1156), False, None, None),
         ((0.326, 4.54, 11.79, 0.791, 0.1156), False, None, None),
         ((0.132, 4.93, 9.89, 0.591, 0.1577), False, None, None),
         ((0.079, 4.84, 6.47, 0.704, 0.1404), False, None, None),
         ((0.102, 3.85, 7.83, 0.553, 0.1252), False, None, None),
         ((0.121, 8.55, 8.09, 0.688, 0.1577), False, None, None)]

#: massless neutrinos, the cosmology of arXiv:2611.07035: (n, r, t_u) -> mochi_class' w0, t_u at
#: Omega_de = 1e-3, redshift of that point, and the t_u for which that t_u is 8 (first) or 9 (second)
PIVOT = [((0.25, -6., 8.), -0.718634, 7.830383, 5.6763, (8., 8.169644)),
         ((0.125, -3., 9.), -0.553182, 8.646674, 10.7694, (9., 9.352946))]


def _columns():
    n, r, tu, h, omega_cdm = (np.array(column) for column in zip(*[truth[0] for truth in TRUTH]))
    return n, r, tu, dict(h=h, omega_cdm=omega_cdm, **MASSIVE)


def test_verdicts_reproduce_mochiclass():
    n, r, tu, cosmo = _columns()
    expected = np.array([truth[1] for truth in TRUTH])
    assert np.array_equal(sbss.stable(n, r, tu, **cosmo), expected)
    s = sbss.scan(n, r, tu, **cosmo)
    # the refused ones have a history with a gradient instability (mochi_class: "Gradient instability for scalar field perturbations")
    assert np.all(s['history']) and np.array_equal(s['min_alpha_cs2'] >= 0., expected) and np.all(s['min_alpha'] > 0.)
    for i, (_, accepted, w0, tu_star) in enumerate(TRUTH):
        if accepted:
            assert abs(s['w0'][i] - w0) < 2e-6, (i, s['w0'][i], w0)
            assert abs(s['tu_star'][i] - tu_star) < 2e-6, (i, s['tu_star'][i], tu_star)
            assert abs(s['residual'][i]) < 1e-10 and s['min_alpha'][i] > 0. and s['min_alpha_cs2'][i] > 0.


def test_scalar_and_traced_agree_with_batch():
    import jax
    n, r, tu, cosmo = _columns()
    batch = sbss.stable(n, r, tu, qs_pole=True, **cosmo)
    one = [bool(sbss.stable(n[i], r[i], tu[i], qs_pole=True, h=cosmo['h'][i], omega_cdm=cosmo['omega_cdm'][i], **MASSIVE)) for i in (0, 3, 9)]
    assert one == [bool(batch[i]) for i in (0, 3, 9)]
    traced = jax.jit(jax.vmap(lambda n, r, tu, h, omega_cdm: sbss.stable(n, r, tu, qs_pole=True, h=h, omega_cdm=omega_cdm, **MASSIVE)))
    assert np.array_equal(np.asarray(traced(n, r, tu, cosmo['h'], cosmo['omega_cdm'])), batch)


def test_pivot_and_inverse_map():
    for (n, r, tu), w0, tu_star, z_star, (target, tu_expected) in PIVOT:
        s = sbss.scan(n, r, tu, **MASSLESS)
        assert bool(s['history'])
        assert abs(s['w0'] - w0) < 2e-6 and abs(s['tu_star'] - tu_star) < 2e-6 and abs(s['z_star'] - z_star) < 1e-4
        assert abs(s['tu'] - tu) < 1e-12
        found, residual = sbss.tu_of_tu_star(n, r, target, **MASSLESS)
        assert abs(float(found) - tu_expected) < 2e-6 and abs(float(residual)) < 1e-8
    # the shift-symmetric model has u = 0 throughout
    s = sbss.scan(0.25, 0., 0., **MASSLESS)
    assert bool(s['history']) and s['u_star'] == 0. and abs(s['w0'] + 1.155229) < 2e-6


def test_source_and_table():
    eta = np.linspace(sbss.XNOW - 0.2, 0., 128)
    n, r, tu = 0.25, -6., 8.
    s = sbss.solve(n, r, tu, eta=eta, **MASSLESS)
    c = sbss.eft_finite_coefficients(n, r, tu, eta, **MASSLESS)
    assert np.all(c['h1'] == 1.) and np.allclose(c['N5'], c['N3'] + 0.5 * s['x_g']**2, rtol=1e-14, atol=0.)
    # the coupling at large k is 1 + alpha_B^2 / (2 alpha c_s^2)
    assert np.allclose(c['N5'] / c['N3'], 1. + s['x_g']**2 / (2. * s['alpha'] * s['cs2']), rtol=1e-12)
    # on the matter-era scaling solution: x_g = 2 n Omega_de, N3 = n Omega_de / 2, the pole at sqrt(27/2) a H
    i = np.argmin(np.abs(eta + np.log(31.)))
    assert abs(s['x_g'][i] / (2. * n * s['Omega_de'][i]) - 1.) < 2e-2
    assert abs(s['k_pole'][i] / s['aH'][i] / np.sqrt(13.5) - 1.) < 5e-2
    assert 5.0e-3 < float(s['k_pole_max']) < 5.3e-3
    # the criterion: accepted at the default (1e-2 since 2026-12-13), refused at the former 5e-3
    assert mcs.QS_K_POLE_MAX == 1e-2
    assert bool(sbss.stable(n, r, tu, qs_pole=True, **MASSLESS)) and not bool(sbss.stable(n, r, tu, qs_pole=True, qs_pole_kmax=5e-3, **MASSLESS))
    # the table: w is the logarithmic slope of the density, the density is 1 today
    table = sbss.de_interpolators(n, r, tu, eta=eta, **MASSLESS)
    assert abs(table['de_lnrho_grid'][-1]) < 1e-12
    slope = np.gradient(table['de_lnrho_grid'], eta)
    assert np.max(np.abs(slope + 3. * (1. + table['de_w_grid']))[2:-2]) < 2e-3
    both = sbss.fkpt_interpolators(n, r, tu, eta=eta, **MASSLESS)
    assert np.array_equal(both['de_w_grid'], table['de_w_grid']) and np.allclose(both['eftde_n5_interp'](eta), c['N5'], rtol=1e-13)


def test_inputs():
    n = np.array([0.125, 0.25])
    lo, hi = sbss.f_window(n)
    f = sbss.f_baseline(n)
    assert np.all((lo < f) & (f < hi))
    assert np.allclose(sbss.f_of_tf(n, 0.), lo) and np.allclose(sbss.f_of_tf(n, 1.), hi)
    assert np.allclose(sbss.tu_of_u(sbss.u_ref_of_tu(7.3)), 7.3)
    # the baseline through f_ini and through tf give the same model
    tf = (f - lo) / (hi - lo)
    a = sbss.scan(n, -4., 6., **MASSLESS)
    b = sbss.scan(n, -4., 6., tf=tf, **MASSLESS)
    assert np.allclose(a['w0'], b['w0'], rtol=1e-9)
    # outside its window the braiding fraction is refused
    assert not np.any(sbss.stable(n, -4., 6., tf=1.2, **MASSLESS)) and not np.any(sbss.stable(n, -4., 6., tf=-0.2, **MASSLESS))


#: (r, t_u, h, omega_b, omega_cdm) at n = 1/4 with one 0.06 eV neutrino -> mochi_class' theta_cosmomc (the CMB pilot of
#: 2026-12-17, DESI-DR2-MG SBSSGravity/pilot_cmb.py: w0 from -1.16 to -0.65)
ANGLE = [((-8.178679, 6.201913, 0.88635522, 0.02086795, 0.08029704), 0.0104298367),
         ((-0.734413, 1.443925, 0.71480594, 0.02498385, 0.13992439), 0.0104307826),
         ((-5.151877, 7.685033, 0.67757246, 0.02149615, 0.12090247), 0.0104213353),
         ((-6.926316, 7.338781, 0.68863382, 0.02195705, 0.11905941), 0.0104078280),
         ((-1.297086, 12.025671, 0.51767545, 0.02393227, 0.17715570), 0.0104144991)]


def test_distance_and_acoustic_angle():
    import jax
    from scipy.integrate import simpson

    r, tu, h, omega_b, omega_cdm = (np.array(column) for column in zip(*[item[0] for item in ANGLE]))
    exact = np.array([item[1] for item in ANGLE])
    cosmo = dict(h=h, omega_b=omega_b, omega_cdm=omega_cdm, m_ncdm=0.06, N_ur=2.0328)
    a = sbss.acoustic_angle(0.25, r, tu, **cosmo)
    # the closed form sits 3.3e-4 (omega_cdm = 0.18) to 4.1e-4 (0.08) above the exact angle whatever the dark energy:
    # with the model's own distance the offset is that of LCDM at the same densities, a function of them alone
    offset = a['theta'] / exact - 1.
    assert np.allclose(offset, [4.059e-4, 3.532e-4, 3.693e-4, 3.705e-4, 3.304e-4], rtol=0., atol=3e-7), offset
    # ... which the closed form alone does not have: the model moves the distance by 0.3% to 2% at these five
    assert np.all(np.abs(a['distance_ratio'] - 1.) > 2e-3) and np.all(np.abs(a['distance_ratio'] - 1.) < 6e-2)
    # the distance against a quadrature of the history itself, and the LCDM one against its closed integrand
    z = a['z_star_cmb'][0]
    eta = np.linspace(-np.log1p(z), 0., 4097)
    s = sbss.solve(0.25, r[0], tu[0], eta=eta, **{name: value[0] if np.ndim(value) else value for name, value in cosmo.items()})
    assert abs(simpson(np.exp(-eta) / np.sqrt(s['E2']), x=eta) / a['distance'][0] - 1.) < 1e-8
    rest = s['E2'] * (1. - s['Omega_de'])
    assert abs(simpson(np.exp(-eta) / np.sqrt(rest + 1. - rest[-1]), x=eta) / a['distance_lcdm'][0] - 1.) < 1e-8
    assert np.allclose(sbss.distance_ratio(0.25, r, tu, a['z_star_cmb'], nquad=2048, **cosmo)['distance_ratio'], a['distance_ratio'], rtol=1e-9)
    # one model, and traced, agree with the batch
    one = sbss.acoustic_angle(0.25, r[1], tu[1], h=h[1], omega_b=omega_b[1], omega_cdm=omega_cdm[1], m_ncdm=0.06, N_ur=2.0328)
    assert np.ndim(one['theta']) == 0 and abs(one['theta'] / a['theta'][1] - 1.) < 1e-12
    traced = jax.jit(jax.vmap(lambda r, tu, h, omega_b, omega_cdm: sbss.acoustic_angle(0.25, r, tu, h=h, omega_b=omega_b, omega_cdm=omega_cdm, m_ncdm=0.06, N_ur=2.0328)['theta']))
    assert np.allclose(np.asarray(traced(r, tu, h, omega_b, omega_cdm)), a['theta'], rtol=1e-12)
    # the inverse: the h of an angle, nan where the bracket holds none
    found, info = sbss.solve_acoustic_angle(a['theta'], 0.25, r, tu, omega_b=omega_b, omega_cdm=omega_cdm, m_ncdm=0.06, N_ur=2.0328)
    assert np.all(info['found']) and np.allclose(found, h, rtol=0., atol=2e-8) and np.allclose(info['w0'], a['w0'], atol=1e-6)
    none, info = sbss.solve_acoustic_angle(np.array([0.0090, 0.0125]), 0.25, -3., 8., omega_b=0.0224, omega_cdm=0.12, m_ncdm=0.06, N_ur=2.0328)
    assert np.all(np.isnan(none)) and not np.any(info['found'])


def test_emulator_cut():
    # the emulators' cut on the equation of state today and on the early dark energy: for r < 0 the (r, t_u) plane
    # at n = 1/4 is viable everywhere, and the cut keeps the plateau and the rise (72%)
    r, tu = np.meshgrid(np.linspace(-10., 0., 21), np.linspace(0., 13., 27), indexing='ij')
    plain = sbss.stable(0.25, r, tu, qs_pole=True)
    w0 = sbss.stable(0.25, r, tu, qs_pole=True, w0_max=-0.5)
    both = sbss.stable(0.25, r, tu, qs_pole=True, w0_max=-0.5, early_max=0.01, z_early=10.)
    s = sbss.solve(0.25, r, tu, eta=np.array([-np.log(11.)]))
    assert plain.all()
    assert np.array_equal(w0, s['w0'] < -0.5) and np.array_equal(both, (s['w0'] < -0.5) & (s['Omega_de'][..., 0] < 0.01))
    assert 0.70 < both.mean() < 0.75 and both.sum() <= w0.sum()
    # the plateau: r does not matter at t_u = 0, and w0 < -1 there
    assert np.allclose(s['w0'][:, 0], s['w0'][0, 0], atol=1e-9) and s['w0'][0, 0] < -1.


if __name__ == '__main__':

    test_verdicts_reproduce_mochiclass()
    test_scalar_and_traced_agree_with_batch()
    test_pivot_and_inverse_map()
    test_source_and_table()
    test_inputs()
    test_distance_and_acoustic_angle()
    test_emulator_cut()
    print('all tests passed')

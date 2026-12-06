"""The polynomial engine in pieces along one parameter.

What is claimed and therefore tested: a target that is hard in a slab is fitted better in two pieces than in one
with the same nodes; each piece is exact on what a polynomial can represent; the prediction is the right piece on
each side of the seam, for a point or a batch, eagerly or traced, and its derivative is finite and right on both
sides; the engine is reached through the polynomial engine's `pieces` option and survives a write and a read; with
`blend` the pieces are joined across the overlap without a jump, each piece untouched outside it.
"""

import numpy as np
import pytest

from cosmoprimo.emulators.tools import Emulator, Space
from cosmoprimo.emulators.tools.piecewise import PiecewisePolynomialEngine
from cosmoprimo.emulators.tools.polynomial import PolynomialEngine


PARAMS = ['x', 'y']
LIMITS = {'x': (-1., 1.), 'y': (-1., 1.)}
SEAM = 0.5
GRID = np.linspace(0.5, 1.5, 4)


def ramp(params):
    """Smooth, and steep in the slab x > 0.5: a ramp that switches on within 0.2 of the edge, as the early dark
    energy of a w0wa background does towards the cut on w0 + wa."""
    x, y = params['x'], params['y']
    return {'f': GRID * (1. + 0.3 * y) + np.exp(20. * (x - 1.)) * (1. + 0.5 * y * GRID)}


def two_polynomials(params):
    """A different polynomial on each side of the seam, with a jump: only a fit in pieces represents it."""
    x, y = params['x'], params['y']
    low = 1. + x + 2. * x * y - y ** 2
    high = -2. + 3. * x ** 2 - x * y + 0.5 * y
    return {'f': GRID * (low if x < SEAM else high)}


def samples(count, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(*LIMITS[name], count) for name in PARAMS])


def evaluate(target, nodes):
    return np.array([target(dict(zip(PARAMS, row)))['f'] for row in nodes])


def engine(**pieces):
    spec = {'param': 'x', 'seams': [SEAM], **pieces}
    return PiecewisePolynomialEngine(PARAMS, LIMITS, order=4, budget=4, pieces=spec)


def test_two_pieces_are_exact_where_one_polynomial_cannot_be():
    """Each side of the seam is a polynomial of degree 2, and they differ: one fit of the box cannot follow both,
    two fits reproduce each to rounding. No overlap: a piece fitted past a jump would be fitted on the other
    side's polynomial too."""
    nodes = samples(400)
    values = evaluate(two_polynomials, nodes)
    fitted = engine().fit(nodes, values)
    single = PolynomialEngine(PARAMS, LIMITS, order=4, budget=4).fit(nodes, values)
    for point in ([0.2, -0.3], [0.49, 0.9], [0.51, 0.9], [0.9, -0.6], [-0.95, 0.1]):
        truth = two_polynomials(dict(zip(PARAMS, point)))['f']
        assert np.allclose(fitted.predict(np.array(point)), truth, rtol=1e-9, atol=1e-10)
    worst = max(np.max(np.abs(np.asarray(single.predict(np.array(point))) - two_polynomials(dict(zip(PARAMS, point)))['f']))
                for point in ([0.49, 0.9], [0.51, 0.9]))
    assert worst > 1e-2


def test_a_slab_fitted_on_its_own_beats_the_whole_box_with_the_same_nodes():
    """The reason the engine exists. Same nodes, same degree: the fit of the whole box shares its terms between the
    ramp and the rest, the pieces do not."""
    nodes, tests = samples(600), samples(300, seed=1)
    values = evaluate(ramp, nodes)
    truth = evaluate(ramp, tests)
    single = PolynomialEngine(PARAMS, LIMITS, order=6, budget=6).fit(nodes, values)
    pieces = PiecewisePolynomialEngine(PARAMS, LIMITS, order=6, budget=6,
                                       pieces={'param': 'x', 'seams': [SEAM], 'overlap': 0.05}).fit(nodes, values)
    error = lambda fitted: np.max(np.abs(np.asarray(fitted.predict(tests.T)).T - truth))    # noqa: E731
    assert error(pieces) < 0.2 * error(single)
    # and each piece keeps its own degree when told to: a cheap piece where the target is easy
    cheap = PiecewisePolynomialEngine(PARAMS, LIMITS, order=6, budget=6,
                                      pieces={'param': 'x', 'seams': [SEAM], 'overlap': 0.05, 'orders': [3, 6]}).fit(nodes, values)
    assert [len(piece.powers) for piece in cheap._pieces] == [10, 28]
    assert cheap.nterms == 38 and error(cheap) < 0.5 * error(single)


def test_the_overlap_puts_the_seam_inside_both_pieces():
    """A piece is fitted `overlap` past its seam, so the seam is inside its domain and not on an edge, where a
    least-squares polynomial with no node density is at its worst. Seen as the jump at the seam of a smooth target
    (measured here: 2.4e-2 without, 3.6e-3 with 0.1). Not free: a wider piece has more to fit, and the error at its
    far end grows (8e-2 to 1.4e-1 here), so the overlap is a setting to scan, not a default to trust."""
    nodes = samples(600)
    values = evaluate(ramp, nodes)

    def jump(overlap):
        fitted = PiecewisePolynomialEngine(PARAMS, LIMITS, order=6, budget=6,
                                           pieces={'param': 'x', 'seams': [SEAM], 'overlap': overlap}).fit(nodes, values)
        ys = np.linspace(-0.9, 0.9, 7)
        below = np.asarray(fitted.predict(np.array([np.full(7, SEAM - 1e-9), ys])))
        above = np.asarray(fitted.predict(np.array([np.full(7, SEAM + 1e-9), ys])))
        return np.max(np.abs(above - below))

    assert jump(0.1) < 0.5 * jump(0.)
    # the fit ranges, in the pieces' own domains
    fitted = engine(overlap=0.1).fit(nodes, values)
    assert np.allclose(fitted._pieces[0].domains[0], (-1., SEAM + 0.1))
    assert np.allclose(fitted._pieces[1].domains[0], (SEAM - 0.1, 1.))


def test_a_point_and_a_batch_eager_and_traced_agree():
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    nodes = samples(400)
    fitted = engine(overlap=0.05).fit(nodes, evaluate(ramp, nodes))
    points = np.array([[0.2, -0.3], [SEAM, 0.4], [0.51, 0.9], [0.99, -0.6], [-1., 1.]])
    one_by_one = np.array([np.asarray(fitted.predict(point)) for point in points])
    assert np.allclose(np.asarray(fitted.predict(points.T)).T, one_by_one, rtol=1e-12, atol=1e-14)
    traced = jax.jit(fitted.predict)
    assert np.allclose(np.array([traced(jax.numpy.asarray(point)) for point in points]), one_by_one, rtol=1e-12, atol=1e-14)
    # each side is its own piece, evaluated where it was fitted
    assert np.allclose(one_by_one[0], np.asarray(fitted._pieces[0].predict(points[0])))
    assert np.allclose(one_by_one[3], np.asarray(fitted._pieces[1].predict(points[3])))
    assert np.allclose(one_by_one[1], np.asarray(fitted._pieces[1].predict(points[1])))     # the seam belongs to the upper piece


def test_the_derivative_is_finite_and_that_of_the_piece_in_use():
    """`where` differentiates both branches. Each piece is evaluated with the split parameter clipped into its own
    interval, so the discarded branch is finite with a zero derivative -- not the NaN of a polynomial evaluated far
    outside its domain."""
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    nodes = samples(400)
    fitted = engine(overlap=0.05).fit(nodes, evaluate(ramp, nodes))
    jacobian = jax.jit(jax.jacobian(fitted.predict))
    step = 1e-6
    for point in ([-0.9, 0.2], [0.3, -0.5], [0.7, 0.1], [0.95, 0.9]):
        point = np.array(point)
        got = np.asarray(jacobian(jax.numpy.asarray(point)))
        assert np.all(np.isfinite(got))
        for index in range(2):
            shift = np.zeros(2); shift[index] = step
            reference = (np.asarray(fitted.predict(point + shift)) - np.asarray(fitted.predict(point - shift))) / (2. * step)
            assert np.allclose(got[:, index], reference, rtol=1e-5, atol=1e-7)


def test_a_blend_across_the_overlap_has_no_jump_and_leaves_each_piece_alone_outside_it():
    """`blend`: in the zone seam -+ overlap, which both pieces are fitted on, the prediction is their weighted mean,
    the weight a smoothstep of the split parameter; outside the zone it is the piece in use, to rounding. So the
    seam's jump is gone, the derivative is continuous, and no piece is used at the very edge of its fit."""
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    nodes = samples(600)
    values = evaluate(ramp, nodes)
    overlap = 0.1
    blended = engine(overlap=overlap, blend=True).fit(nodes, values)
    switched = engine(overlap=overlap).fit(nodes, values)
    ys = np.linspace(-0.9, 0.9, 7)
    at = lambda fitted, x: np.asarray(fitted.predict(np.array([np.full(7, x), ys])))     # noqa: E731
    low, high = blended._pieces
    # outside the zone: the same pieces, the one in use
    for x in (-0.7, SEAM - overlap - 1e-3, SEAM + overlap + 1e-3, 0.9):
        assert np.allclose(at(blended, x), at(switched, x), rtol=1e-12, atol=1e-14)
    # at the zone's ends one piece alone, at the seam the mean of the two, in between the smoothstep
    assert np.allclose(at(blended, SEAM - overlap), at(low, SEAM - overlap), rtol=1e-12, atol=1e-14)
    assert np.allclose(at(blended, SEAM + overlap), at(high, SEAM + overlap), rtol=1e-12, atol=1e-14)
    assert np.allclose(at(blended, SEAM), 0.5 * (at(low, SEAM) + at(high, SEAM)), rtol=1e-12, atol=1e-14)
    x = SEAM + 0.25 * overlap * 2. - overlap      # a quarter of the way across the zone
    weight = 0.25 ** 2 * (3. - 2. * 0.25)
    assert np.allclose(at(blended, x), (1. - weight) * at(low, x) + weight * at(high, x), rtol=1e-12, atol=1e-14)
    # no jump where the switched fit has one
    jump = lambda fitted: np.max(np.abs(at(fitted, SEAM + 1e-9) - at(fitted, SEAM - 1e-9)))     # noqa: E731
    assert jump(switched) > 1e-4 and jump(blended) < 1e-3 * jump(switched)
    # a point and a batch, eager and traced, agree
    points = np.array([[0.2, -0.3], [SEAM - 0.04, 0.4], [SEAM, 0.4], [SEAM + 0.07, 0.9], [0.99, -0.6]])
    one_by_one = np.array([np.asarray(blended.predict(point)) for point in points])
    assert np.allclose(np.asarray(blended.predict(points.T)).T, one_by_one, rtol=1e-12, atol=1e-14)
    traced = jax.jit(blended.predict)
    assert np.allclose(np.array([traced(jax.numpy.asarray(point)) for point in points]), one_by_one, rtol=1e-12, atol=1e-14)
    # the derivative is finite, right inside the zone and at the seam, and continuous across the zone's ends
    jacobian = jax.jit(jax.jacobian(blended.predict))
    step = 1e-6
    for point in ([0.3, -0.5], [SEAM - 0.06, 0.2], [SEAM, 0.1], [SEAM + 0.03, -0.7], [0.95, 0.9]):
        point = np.array(point)
        got = np.asarray(jacobian(jax.numpy.asarray(point)))
        assert np.all(np.isfinite(got))
        for index in range(2):
            shift = np.zeros(2); shift[index] = step
            reference = (np.asarray(blended.predict(point + shift)) - np.asarray(blended.predict(point - shift))) / (2. * step)
            assert np.allclose(got[:, index], reference, rtol=1e-5, atol=1e-6)
    for end in (SEAM - overlap, SEAM + overlap):
        inside, outside = (np.asarray(jacobian(jax.numpy.asarray([end + shift, 0.3]))) for shift in (-1e-7, 1e-7))
        assert np.allclose(inside, outside, rtol=1e-4, atol=1e-5)


def test_the_seam_is_given_in_the_physical_value_of_a_transformed_parameter():
    """The box is in the expansion variable, the seam is not: with a transform on the split parameter the pieces'
    domains are the transformed interval, and a prediction switches at the physical value."""
    limits = {'x': (np.log(0.1), np.log(10.)), 'y': (-1., 1.)}
    target = lambda x, y: np.array([np.log(x) * (1. + y), np.where(x < 1., x, x ** 2 + 3.)])       # noqa: E731
    rng = np.random.default_rng(3)
    nodes = np.column_stack([np.exp(rng.uniform(*limits['x'], 500)), rng.uniform(-1., 1., 500)])
    values = np.array([target(*row) for row in nodes])
    fitted = PiecewisePolynomialEngine(PARAMS, limits, transform={'x': 'log'}, order=8, budget=8,
                                       pieces={'param': 'x', 'seams': [1.]}).fit(nodes, values)
    assert np.allclose(fitted._pieces[0].domains[0], (np.log(0.1), 0.))
    assert np.allclose(fitted._pieces[1].domains[0], (0., np.log(10.)))
    for point in ([0.3, 0.2], [0.99, -0.4], [1.01, -0.4], [7., 0.9]):
        assert np.allclose(fitted.predict(np.array(point)), target(*point), rtol=2e-3, atol=2e-3)


def test_an_output_without_the_split_parameter_is_one_piece():
    nodes = samples(200)[:, 1:]
    fitted = PiecewisePolynomialEngine(['y'], {'y': (-1., 1.)}, order=3, pieces={'param': 'x', 'seams': [SEAM]})
    fitted.fit(nodes, nodes ** 3 - nodes)
    assert len(fitted._pieces) == 1
    assert np.allclose(fitted.predict(np.array([0.3])), 0.3 ** 3 - 0.3)


def test_contracting_the_output_contracts_every_piece():
    nodes = samples(400)
    values = evaluate(ramp, nodes)
    matrix = np.random.default_rng(2).normal(size=(2, len(GRID)))
    fitted = engine(overlap=0.05).fit(nodes, values)
    for point in (np.array([0.2, -0.3]), np.array([0.8, 0.4])):
        before = matrix @ np.asarray(fitted.predict(point))
        contracted = engine(overlap=0.05).fit(nodes, values).contract(matrix)
        assert np.allclose(contracted.predict(point), before, rtol=1e-12, atol=1e-13)


def test_the_option_of_the_polynomial_engine_selects_it_and_a_written_emulator_reads_back(tmp_path):
    """`pieces` is an option, not an engine name: whatever asks whether the engine is 'polynomial' still gets yes,
    and the saved engine is rebuilt as the piecewise one it is."""
    space = Space(bounds=LIMITS)
    emulator = Emulator(ramp, space, engine='polynomial', pieces={'param': 'x', 'seams': [SEAM], 'overlap': 0.05})
    emulator.train(order=6, budget=6, oversampling=6.)
    assert emulator.engine_name == 'polynomial'
    built = emulator._engines['f'][0]
    assert isinstance(built, PiecewisePolynomialEngine) and len(built._pieces) == 2
    plain = Emulator(ramp, space, engine='polynomial')
    plain.train(order=6, budget=6, oversampling=6.)
    assert type(plain._engines['f'][0]) is PolynomialEngine
    tests = samples(100, seed=5)
    error = lambda emu: max(np.max(np.abs(np.asarray(emu.predict(x=x, y=y)['f']) - ramp({'x': x, 'y': y})['f'])) for x, y in tests)   # noqa: E731
    assert error(emulator) < 0.3 * error(plain)
    loaded = Emulator.read(emulator.write(str(tmp_path / 'pieces.h5')))
    assert isinstance(loaded._engines['f'][0], PiecewisePolynomialEngine)
    assert loaded._engines['f'][0].blend is False and 'blend' not in built.__getstate__()     # as written before the option
    for x, y in tests[:10]:
        assert np.allclose(loaded.predict(x=x, y=y)['f'], emulator.predict(x=x, y=y)['f'], rtol=1e-12, atol=0.)
    # the blended join is part of what is saved
    blended = Emulator(ramp, space, engine='polynomial', pieces={'param': 'x', 'seams': [SEAM], 'overlap': 0.1, 'blend': True})
    blended.train(order=6, budget=6, oversampling=6.)
    assert blended._engines['f'][0].blend is True
    loaded = Emulator.read(blended.write(str(tmp_path / 'blended.h5')))
    assert loaded._engines['f'][0].blend is True
    for x, y in [(SEAM - 0.05, 0.3), (SEAM, -0.2), (SEAM + 0.02, 0.8), (0.1, 0.1)]:
        assert np.allclose(loaded.predict(x=x, y=y)['f'], blended.predict(x=x, y=y)['f'], rtol=1e-12, atol=0.)
    below, above = (np.asarray(loaded.predict(x=SEAM + shift, y=0.4)['f']) for shift in (-1e-9, 1e-9))
    assert np.max(np.abs(above - below)) < 1e-6


def test_what_is_refused():
    with pytest.raises(ValueError, match='param'):
        PiecewisePolynomialEngine(PARAMS, LIMITS, pieces={'seams': [0.]})
    with pytest.raises(ValueError, match='orders'):
        PiecewisePolynomialEngine(PARAMS, LIMITS, pieces={'param': 'x', 'seams': [0.], 'orders': [3]})
    with pytest.raises(ValueError, match='unknown keys'):
        PiecewisePolynomialEngine(PARAMS, LIMITS, pieces={'param': 'x', 'seams': [0.], 'margin': 0.1})
    with pytest.raises(ValueError, match='needs an overlap'):
        PiecewisePolynomialEngine(PARAMS, LIMITS, pieces={'param': 'x', 'seams': [0.], 'blend': True})
    with pytest.raises(ValueError, match='further apart'):
        PiecewisePolynomialEngine(PARAMS, LIMITS, pieces={'param': 'x', 'seams': [0., 0.15], 'overlap': 0.1, 'blend': True})
    with pytest.raises(ValueError, match='not fitted'):
        engine().predict(np.array([0., 0.]))
    with pytest.raises(ValueError, match='empty inside the box'):
        engine(seams=[2.]).fit(samples(50), np.ones((50, 1)))
    with pytest.raises(ValueError, match='option of the'):
        Emulator(ramp, Space(bounds=LIMITS), engine='chebyshev', pieces={'param': 'x', 'seams': [SEAM]}).train(budget=2)


def test_the_pieces_take_the_anisotropy_of_the_engine():
    """A fit in pieces over a weighted total degree (`anisotropy`): every piece is fitted over that set, with its
    own budget where `orders` gives one."""
    nodes = samples(400)
    values = evaluate(ramp, nodes)
    spec = {'param': 'x', 'seams': [SEAM], 'orders': [4, 3]}
    fitted = PiecewisePolynomialEngine(PARAMS, LIMITS, order=4, budget=4, anisotropy={'y': 2.}, pieces=spec).fit(nodes, values)
    assert [len(piece.powers) for piece in fitted._pieces] == [9, 6]
    assert all(piece.anisotropy == {'x': 1., 'y': 2.} for piece in fitted._pieces)
    again = PiecewisePolynomialEngine.from_state(fitted.__getstate__())
    point = np.array([0.7, 0.2])
    assert np.allclose(np.asarray(again.predict(point)), np.asarray(fitted.predict(point)), rtol=0., atol=1e-14)

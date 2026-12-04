"""Tests for the numpy / jax dispatch helpers."""

import numpy as np
import pytest

from cosmoprimo.jax import switch

BRANCHES = [lambda x: x, lambda x: 2. * x, lambda x: 3. * x]


def test_switch_on_a_concrete_index_calls_the_branch(monkeypatch):
    """Outside a trace the index is known. ``jax.lax.switch`` would compile its branches at every
    call: 56 ms each on the curvature switch of the distance functions, which an emulator's training
    calls three times per node."""
    jax = pytest.importorskip('jax')
    x = jax.numpy.asarray(1.5)
    expected = [float(jax.lax.switch(index, BRANCHES, x)) for index in range(3)]

    def forbidden(*args, **kwargs):
        raise AssertionError('jax.lax.switch called with a concrete index')

    monkeypatch.setattr(jax.lax, 'switch', forbidden)
    for index in range(3):
        for value in (index, np.int64(index), jax.numpy.asarray(index)):
            assert float(switch(value, BRANCHES, x)) == expected[index]
    # clipped, as jax.lax.switch clips
    assert float(switch(jax.numpy.asarray(7), BRANCHES, x)) == expected[2]
    assert float(switch(-1, BRANCHES, x)) == expected[0]


def test_switch_inside_a_trace_still_switches():
    jax = pytest.importorskip('jax')
    traced = jax.jit(lambda index, x: switch(index, BRANCHES, x))
    assert [float(traced(index, 1.5)) for index in range(3)] == [1.5, 3., 4.5]
    # a concrete index with traced operands needs no switch either
    assert float(jax.jit(lambda x: switch(1, BRANCHES, x))(1.5)) == 3.
    assert float(jax.grad(lambda x: switch(jax.numpy.asarray(2), BRANCHES, x))(1.5)) == 3.

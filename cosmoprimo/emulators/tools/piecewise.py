"""A polynomial regression in pieces along one parameter.

One polynomial over a box spends its degrees where the target is hardest, and pays for it everywhere: a least-squares
fit shares its terms between the regions the nodes weight. When the hard region is a slab along one parameter, two
fits -- one of the slab, one of the rest -- each reach, at a lower degree, what one fit of the whole box does not
reach at a higher one. Measured 2026-12-03 on the w0waCDM + EFT-of-dark-energy linear spectra, where the early dark
energy switches on within 0.2 of the cut w0 + wa < -0.3: the same nodes, P_dd at k = 0.02-0.2, exact leave-one-out
error at the nodes of the slab -0.5 <= w0 + wa < -0.3, median (95th percentile)::

    the whole box, total degree 8 (3003 terms)       5.3e-4 (3.9e-3)
    the slab alone, total degree 6 (924 terms)       3.9e-4 (1.6e-3)
    the slab alone, total degree 7 (1716 terms)      2.0e-4 (9.0e-4)

This engine is :class:`~.polynomial.PolynomialEngine` with that split made for it::

    Emulator(target, space, engine='polynomial', order=8, budget=8,
             pieces={'param': 'w0pwa', 'seams': [-0.5], 'overlap': 0.05, 'orders': [8, 8]})

``pieces`` -- the option that selects this class -- names the parameter, the seam(s) in its PHYSICAL value, how far
past a seam each piece is fitted (so that the seam lies inside the domain of both pieces rather than on an edge of
each, where a polynomial is at its worst), and optionally the total degree of each piece, lowest values of the
parameter first. The nodes are those of the plain engine over the whole box, or whatever ``train(given_nodes=...)``
is handed: each piece is fitted on the nodes that fall in its interval.

A prediction evaluates every piece, each with the split parameter clipped into its own interval, and keeps the one
the point belongs to (``where``). Clipping first is what makes this safe to differentiate: no piece is ever
evaluated outside the interval it was fitted over, so the branch not taken is finite and contributes a zero
derivative rather than a NaN. The price is that a call costs the sum of the pieces' terms.

At a seam the prediction jumps by the difference of two fits' errors there -- of the order of the fits' own
accuracy. An output that is not expanded in the split parameter is fitted in one piece.

``'blend': True`` joins the pieces smoothly instead. In the zone ``seam -+ overlap``, which both pieces are fitted
on, the prediction is their weighted mean, the weight a smoothstep of the split parameter (physical value) across
the zone; outside it, the piece the point belongs to, as before. The prediction is then continuous with a continuous
first derivative, and no piece is used at the very edge of its fit, where a polynomial is at its worst and where the
whole-box fit, which has the seam in its interior, would otherwise be the better of the two. It needs an overlap,
and seams further apart than twice that. Measured 2026-12-03 on the lensed CMB spectra of the same model (TT, TE, EE
in two pieces of total degree 6 along c_M, seam -0.4; 28 600 nodes; chi2 of the leave-one-out error against cosmic
variance over ell 30-3000, median (95th percentile) over the nodes within 0.02 of the seam, below | above)::

    the whole box, total degree 7                    0.33 (1.05) | 0.28 (0.90)
    two pieces, overlap 0.02, switched at the seam   0.33 (1.76) | 0.42 (3.49)
    two pieces, overlap 0.1, switched at the seam    0.21 (0.93) | 0.26 (1.18)
    two pieces, overlap 0.1, blended                 0.18 (0.92) | 0.15 (0.79)

and on the likelihood the switched fit stepped by 0.03 (median) to 0.2 (worst) in chi2 across the seam.
"""

import logging

import numpy as np

from cosmoprimo.jax import numpy_jax

from .engines import _as_float_array
from .polynomial import PolynomialEngine


class PiecewisePolynomialEngine(PolynomialEngine):
    """:class:`~.polynomial.PolynomialEngine` fitted in pieces along one parameter; see the module docstring."""
    name = 'piecewise'
    logger = logging.getLogger('PiecewisePolynomialEngine')

    def __init__(self, params, limits, pieces=None, **kwargs):
        super().__init__(params, limits, **kwargs)
        spec = dict(pieces or {})
        if 'param' not in spec or 'seams' not in spec:
            raise ValueError("pieces needs 'param' (the parameter split along) and 'seams' (its physical values "
                             f"at the seams); got {pieces!r}")
        self.split = str(spec.pop('param'))
        self.seams = sorted(float(value) for value in np.atleast_1d(spec.pop('seams')))
        if not self.seams or len(set(self.seams)) != len(self.seams):
            raise ValueError(f'pieces needs at least one seam, each given once; got {self.seams}')
        self.overlap = float(spec.pop('overlap', 0.))
        if self.overlap < 0.:
            raise ValueError(f'overlap must be non-negative; got {self.overlap}')
        orders = spec.pop('orders', None)
        self.orders = None if orders is None else [int(value) for value in orders]
        if self.orders is not None and len(self.orders) != len(self.seams) + 1:
            raise ValueError(f'{len(self.seams)} seam(s) make {len(self.seams) + 1} pieces; got orders {self.orders}')
        self.blend = bool(spec.pop('blend', False))
        if self.blend and not self.overlap > 0.:
            raise ValueError('blend joins the pieces across the zone seam -+ overlap, which both are fitted on: '
                             'it needs an overlap > 0')
        if self.blend and any(high - low <= 2. * self.overlap for low, high in zip(self.seams[:-1], self.seams[1:])):
            raise ValueError(f'blend needs the seams further apart than twice the overlap ({self.overlap:g}), or the '
                             f'zones of two seams would meet; got seams {self.seams}')
        if spec:
            raise ValueError(f'unknown keys in pieces: {sorted(spec)}')
        if self.whitened:
            # the split is along a parameter, and a rotated box has no axis that is one
            raise ValueError('a piecewise fit needs an unrotated space (no covariance)')
        self._pieces = None

    # ── the split ─────────────────────────────────────────────────────────────
    def _edges(self):
        """The physical values of the split parameter bounding each piece, from -inf to +inf; one piece (no seam)
        for an output that is not expanded in that parameter."""
        seams = self.seams if self.split in self.params else []
        return [-np.inf] + list(seams) + [np.inf]

    def _piece(self, low, high, order=None):
        """An unfitted :class:`PolynomialEngine` over this engine's box with the split parameter between the
        physical values *low* and *high* (either may be infinite: the end of the box)."""
        limits = dict(self.limits)
        if np.isfinite(low) or np.isfinite(high):
            pair = self._transform_pair(self.split)
            forward = pair[0] if pair is not None else (lambda value: value)
            first, last = (float(value) for value in self.limits[self.split])
            if np.isfinite(low):
                first = max(first, float(forward(np.float64(low))))
            if np.isfinite(high):
                last = min(last, float(forward(np.float64(high))))
            if not last > first:
                raise ValueError(f'the piece of {self.split} between {low} and {high} is empty inside the box '
                                 f'{self.limits[self.split]} (in the expansion variable; a decreasing transform is '
                                 f'not supported)')
            limits[self.split] = (first, last)
        degree = {'order': dict(self.order), 'budget': self.budget} if order is None else {'order': int(order), 'budget': int(order)}
        return PolynomialEngine(self.params, limits, transform=dict(self.transforms), bounds=dict(self.bounds),
                                nsigma=self.nsigma, interaction=self.interaction, basis=self.basis, ridge=self.ridge,
                                anisotropy=None if self.anisotropy is None else dict(self.anisotropy), **degree)

    # ── fit ───────────────────────────────────────────────────────────────────
    def fit(self, inputs, outputs, weights=None):
        """As :meth:`PolynomialEngine.fit`, each piece on the samples of its interval widened by ``overlap``."""
        inputs = np.asarray(inputs, dtype='f8')
        outputs = np.asarray(outputs, dtype='f8')
        if outputs.ndim == 1:
            outputs = outputs[:, None]
        if len(inputs) != len(outputs):
            raise ValueError(f'{len(inputs)} inputs against {len(outputs)} outputs')
        weights = None if weights is None else np.asarray(weights, dtype='f8')
        edges = self._edges()
        value = inputs[:, self.params.index(self.split)] if len(edges) > 2 else None
        pieces, counts = [], []
        for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            # past a seam by `overlap`, never past the end of the box
            low = low - self.overlap if np.isfinite(low) else low
            high = high + self.overlap if np.isfinite(high) else high
            mask = np.ones(len(inputs), dtype='?') if value is None else (value >= low) & (value <= high)
            piece = self._piece(low, high, order=None if self.orders is None or value is None else self.orders[index])
            try:
                piece.fit(inputs[mask], outputs[mask], None if weights is None else weights[mask])
            except ValueError as exc:
                raise ValueError(f'piece {index} of {self.split} ([{low}, {high}], {int(mask.sum())} samples): {exc}') from exc
            pieces.append(piece)
            counts.append(int(mask.sum()))
        self._pieces = pieces
        self.ndropped = int(sum(piece.ndropped for piece in pieces))
        self.residual = float(max(piece.residual for piece in pieces))
        if len(pieces) > 1:
            self.logger.info(f'{len(pieces)} pieces along {self.split} at {self.seams} (overlap {self.overlap:g}'
                             f'{", blended across it" if self.blend else ""}): '
                             + '; '.join(f'{count} samples, {len(piece.powers)} terms, residual {piece.residual:.2e}'
                                         for count, piece in zip(counts, pieces)))
        return self

    # ── prediction ────────────────────────────────────────────────────────────
    def predict(self, values):
        """``values``: physical parameters, in :attr:`params` order (a point, or points along the last axis)."""
        if self._pieces is None:
            raise ValueError('not fitted')
        if len(self._pieces) == 1:
            return self._pieces[0].predict(values)
        xnp = numpy_jax(values)
        values = _as_float_array(xnp, values)
        index = self.params.index(self.split)
        value = values[index]
        edges = self._edges()
        result = None
        for piece, low, high in zip(self._pieces, edges[:-1], edges[1:]):
            if self.blend:
                # the piece is evaluated as far as it was fitted, `overlap` past its seams, and takes over from the
                # pieces below it across the zone low -+ overlap: weight 0 at the zone's lower end, 1 at its upper
                # end, a smoothstep in between (zero slope at both ends, so the derivative is continuous too).
                # Clipped as below: outside its fitted interval a piece is finite, constant, and has weight 0 or
                # the piece above it weight 1
                clipped = xnp.clip(value, low - self.overlap, high + self.overlap)
                point = xnp.concatenate([values[:index], clipped[None], values[index + 1:]], axis=0)
                predicted = piece.predict(point)
                if result is None:
                    result = predicted
                else:
                    x = xnp.clip((value - (low - self.overlap)) / (2. * self.overlap), 0., 1.)
                    result = result + x * x * (3. - 2. * x) * (predicted - result)
                continue
            # clipped into the piece's own interval: no piece is evaluated where it was not fitted, so the branch
            # `where` discards is finite and its derivative is zero, not NaN
            clipped = xnp.clip(value, low, high)
            point = xnp.concatenate([values[:index], clipped[None], values[index + 1:]], axis=0)
            predicted = piece.predict(point)
            result = predicted if result is None else xnp.where(value >= low, predicted, result)
        return result

    def contract(self, matrix):
        """Left-multiply the output by a fixed ``matrix``: every piece's coefficients are contracted."""
        if self._pieces is None:
            raise ValueError('not fitted')
        for piece in self._pieces:
            piece.contract(matrix)
        return self

    @property
    def nterms(self):
        """Terms evaluated by one prediction: the sum over the pieces once fitted, else the plain engine's."""
        if self._pieces is None:
            return super().nterms
        return int(sum(len(piece.powers) for piece in self._pieces))

    # ── state ─────────────────────────────────────────────────────────────────
    def __getstate__(self):
        state = super().__getstate__()
        state.update({'split': self.split, 'seams': list(self.seams), 'overlap': self.overlap, 'orders': self.orders,
                      'pieces': [piece.__getstate__() for piece in self._pieces or []]})
        if self.blend:      # only when on: a file written without it is unchanged, and reads back as switched
            state['blend'] = True
        return state

    @classmethod
    def from_state(cls, state):
        new = super().from_state(state)
        new.split, new.overlap = str(state['split']), float(state['overlap'])
        new.seams = [float(value) for value in np.atleast_1d(state['seams'])]
        new.orders = None if state['orders'] is None else [int(value) for value in np.atleast_1d(state['orders'])]
        new.blend = bool(state['blend']) if 'blend' in state else False      # absent from a file written before the option
        new._pieces = [PolynomialEngine.from_state(piece) for piece in state['pieces']] or None
        return new

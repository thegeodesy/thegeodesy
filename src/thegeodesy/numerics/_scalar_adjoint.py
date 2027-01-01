"""Scaled coefficient responses of unweighted paired scalar synthesis."""

import numpy as np

from ._coefficients import Harmonics, harmonic_size
from ._legendre import _extended_rows
from ._synthesis import _blocks


def _scalar_adjoint(values, degree, phi, lam, block_size):
    """Transpose scalar rows without materialising a site-by-coefficient matrix."""
    c, s = np.zeros((2, harmonic_size(degree)))
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for part, lat, a, b, _ in _blocks(
            degree, phi, lam, None, block_size, extended_degree=True
        ):
            y, ye = np.frexp(values.flat[part][:, None])
            am, ae = np.frexp(a)
            bm, be = np.frexp(b)
            # Combine the signed samples and longitude factors in mantissa
            # form, before applying the basis exponent. Neither a tiny
            # sectorial basis nor a tiny longitude quadrature is rounded
            # to zero before multiplication by a large sample.
            am *= y
            bm *= y
            ae += ye
            be += ye
            offset = 0
            for n, (p, exponent), _, _ in _extended_rows(
                degree, lat, gradient=False, scaled=True
            ):
                end = offset + n + 1
                pm, pe = np.frexp(p)
                power = exponent + pe
                for out, m, e in ((c, am, ae), (s, bm, be)):
                    terms = np.ldexp(pm * m[:, : n + 1], power + e[:, : n + 1])
                    out[offset:end] += terms.sum(axis=0)
                offset = end
    return Harmonics(c, s)

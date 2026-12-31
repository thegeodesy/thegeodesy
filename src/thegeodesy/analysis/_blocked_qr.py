"""Streaming reduction of a weighted constituent design."""

import numpy as np


def checked_float(values):
    """Reject overflow and loss of non-zero magnitudes on narrowing."""
    with np.errstate(over="ignore", under="ignore"):
        result = np.asarray(values, dtype=float)
    if not np.isfinite(result).all() or np.any((values != 0) & (result == 0)):
        raise ValueError("Fit exceeds floating-point range")
    return result


def _blocks(y, z, x, weights, block_size):
    """Whiten in extended precision before choosing common scales."""
    k = 0 if x is None else x.shape[1]
    m = z.shape[1]
    width = k + 2 * m + 1
    for start in range(0, len(y), block_size):
        rows = slice(start, start + block_size)
        block = np.empty((len(y[rows]), width), dtype=np.longdouble)
        if x is not None:
            block[:, :k] = x[rows]
        block[:, k : k + m] = z[rows].real
        np.negative(z[rows].imag, out=block[:, k + m : -1], dtype=np.longdouble)
        block[:, -1] = y[rows]
        if not np.isfinite(block).all():
            raise ValueError("Expected finite observations and columns")

        if weights is not None:
            w = weights[rows]
            if not np.isfinite(w).all() or np.any(w < 0):
                raise ValueError("Expected finite non-negative weights")
            keep = w > 0
            active = w[keep]
            # Check the double range without rounding subnormal weights for whitening.
            with np.errstate(over="ignore", under="ignore"):
                rounded = active.astype(float)
            if not np.isfinite(rounded).all() or np.any(rounded == 0):
                raise ValueError("Positive weights exceed floating-point range")
            block = block[keep]
            block *= np.sqrt(active[:, None], dtype=np.longdouble)
            if not np.isfinite(block).all():
                raise ValueError("Weighted system exceeds floating-point range")
        if len(block):
            yield block


def reduce_system(y, z, x, weights, block_size):
    """Use fixed binary scales across blocks without rescaling columns separately."""
    inputs = y, z, x, weights, block_size
    count = 0
    design_max = response_max = 0
    for block in _blocks(*inputs):
        count += len(block)
        design_max = max(design_max, np.max(np.abs(block[:, :-1])))
        response_max = max(response_max, np.max(np.abs(block[:, -1])))
    if not count:
        raise ValueError("Expected at least one positive weight")

    design_exp = int(np.frexp(design_max)[1])
    response_exp = int(np.frexp(response_max)[1])
    factor = np.empty((0, block.shape[1]))
    for block in _blocks(*inputs):
        with np.errstate(under="raise"):
            np.ldexp(block[:, :-1], -design_exp, out=block[:, :-1])
            np.ldexp(block[:, -1], -response_exp, out=block[:, -1])
        factor = np.linalg.qr(np.vstack((factor, checked_float(block))), mode="r")
        if not np.isfinite(factor).all():
            raise ValueError("QR factor exceeds floating-point range")
    return factor, count, design_exp, response_exp

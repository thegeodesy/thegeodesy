"""Greenwich angles for the printed IERS Conventions (2010)."""

import erfa
import numpy as np


def _doodson(tt, rotation):
    """TN 36 (5.43) and (6.8), in radians, using two-part UT1 and TT."""
    t = ((tt.jd1 - erfa.DJ00) + tt.jd2) / erfa.DJC
    gmst = erfa.gmst06(rotation.jd1, rotation.jd2, tt.jd1, tt.jd2)
    node = erfa.faom03(t)
    moon = erfa.faf03(t) + node
    sun = moon - erfa.fad03(t)
    return np.stack(
        (
            gmst + np.pi - moon,
            moon,
            sun,
            moon - erfa.fal03(t),
            -node,
            sun - erfa.falp03(t),
        ),
        axis=-1,
    )

"""Independent opt-in degree guard for paired gravitational fields."""

from thegeodesy.numerics._coefficients import _degree


def _physical_band(degree, omega):
    """Validate the opt-in scope without evaluating any sites or coefficients."""
    degree = _degree(degree)
    if degree > 3660:
        raise ValueError("Opt-in paired gravitational fields support degrees 0 to 3660")
    if omega is not None:
        raise ValueError("Opt-in paired gravitational fields omit rotation")
    return degree

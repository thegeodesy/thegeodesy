"""Numerical analysis of observations and their uncertainties."""

from ._linear import LinearAdjustment, RankError, adjust_linear
from ._operators import ObservationOperator, ObservationRow
from ._propagation import covariance_factor, cross_covariance, propagate_responses

__all__ = [
    "LinearAdjustment",
    "ObservationOperator",
    "ObservationRow",
    "RankError",
    "adjust_linear",
    "covariance_factor",
    "cross_covariance",
    "propagate_responses",
]

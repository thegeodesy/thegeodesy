"""Numerical analysis of observations and their uncertainties."""

from ._diagnostics import FaultDiagnostics, diagnose_linear
from ._huber import HuberAdjustment, adjust_huber
from ._implicit import ConvergenceError, ImplicitAdjustment, adjust_implicit
from ._linear import LinearAdjustment, RankError, adjust_linear
from ._operators import ObservationOperator, ObservationRow
from ._propagation import covariance_factor, cross_covariance, propagate_responses
from ._sensitivity import HuberSensitivity

__all__ = [
    "ConvergenceError",
    "FaultDiagnostics",
    "HuberAdjustment",
    "HuberSensitivity",
    "ImplicitAdjustment",
    "LinearAdjustment",
    "ObservationOperator",
    "ObservationRow",
    "RankError",
    "adjust_huber",
    "adjust_implicit",
    "adjust_linear",
    "covariance_factor",
    "cross_covariance",
    "diagnose_linear",
    "propagate_responses",
]

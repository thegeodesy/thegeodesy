"""Numerical analysis of observations and their uncertainties."""

from ._andrews import AndrewsLocation, andrews_location
from ._covariance_blocks import covariance_factors
from ._diagnostics import FaultDiagnostics, diagnose_linear
from ._huber import HuberAdjustment, adjust_huber, adjust_huber_observations
from ._implicit import ConvergenceError, ImplicitAdjustment, adjust_implicit
from ._implicit_huber import HuberImplicitAdjustment, adjust_implicit_huber
from ._interpolation import MeasurementInterpolation, interpolate_measurements
from ._linear import LinearAdjustment, RankError, adjust_linear
from ._linear_map import verify_linear_map
from ._operators import ObservationOperator, ObservationRow
from ._propagation import covariance_factor, cross_covariance, propagate_responses
from ._sensitivity import HuberSensitivity, LinearSensitivity
from ._variance import VarianceDesign, variance_design

__all__ = [
    "AndrewsLocation",
    "ConvergenceError",
    "FaultDiagnostics",
    "HuberAdjustment",
    "HuberImplicitAdjustment",
    "HuberSensitivity",
    "ImplicitAdjustment",
    "LinearAdjustment",
    "LinearSensitivity",
    "MeasurementInterpolation",
    "ObservationOperator",
    "ObservationRow",
    "RankError",
    "VarianceDesign",
    "adjust_huber",
    "adjust_huber_observations",
    "adjust_implicit",
    "adjust_implicit_huber",
    "adjust_linear",
    "andrews_location",
    "covariance_factor",
    "covariance_factors",
    "cross_covariance",
    "diagnose_linear",
    "interpolate_measurements",
    "propagate_responses",
    "variance_design",
    "verify_linear_map",
]

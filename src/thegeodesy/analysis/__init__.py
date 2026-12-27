"""Numerical analysis of observations and their uncertainties."""

from ._propagation import covariance_factor, cross_covariance, propagate_responses

__all__ = ["covariance_factor", "cross_covariance", "propagate_responses"]

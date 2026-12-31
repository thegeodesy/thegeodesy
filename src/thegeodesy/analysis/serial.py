"""Stationary exponential noise on a continuous elapsed-time axis.

Use plain numbers in seconds from one fixed origin, without civil clock
steps. Errors add to the measured scalar and have no spatial frame.
For independent unit-variance innovations, retaining a fraction a of
the previous error requires innovation variance sigma² (1 - a²).
Successive retention factors multiply to exp(-elapsed / tau), giving
the exponential covariance within each uninterrupted run.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import exp, expm1, isfinite, sqrt
from numbers import Real
from sys import float_info

import numpy as np


def _check_plain(value, name):
    if hasattr(value, "unit") or hasattr(value, "units"):
        raise ValueError(f"{name} must contain plain numbers without units")
    if np.ma.is_masked(value):
        raise ValueError(f"{name} must not be masked")


def _scalar(value, name):
    _check_plain(value, name)
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be a real scalar")
        value = value[()]
        _check_plain(value, name)
    if (
        isinstance(value, (bool, np.bool_, np.timedelta64))
        or not isinstance(value, Real)
        or not isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(value)


def _vector(values, name):
    _check_plain(values, name)
    # Check each original scalar before NumPy can promote a mixed sequence.
    if isinstance(values, Sequence):
        for item in values:
            _scalar(item, name)
    array = np.asarray(values)
    if array.ndim != 1 or not array.size or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a non-empty real vector")
    array = array.astype(float, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


@dataclass(frozen=True)
class SerialState:
    """Continuation of one realisation.

    Attributes
    ----------
    model : ExponentialNoise
        Parameters used to generate the block.
    epoch_s : float
        Last elapsed time in seconds.
    error : float
        Last additive error in the model unit.
    """

    model: "ExponentialNoise"
    epoch_s: float
    error: float


@dataclass(frozen=True)
class ExponentialNoise:
    """Describe a stationary, zero-mean scalar error.

    Parameters
    ----------
    tau_s : float
        Positive finite correlation time in plain seconds.
    sigma : float
        Non-negative finite standard deviation in the declared unit.
    unit : str
        Non-empty error unit label, for example 'm'. No conversion is made.

    Raises
    ------
    ValueError
        If a parameter is invalid.
    """

    tau_s: float
    sigma: float
    unit: str

    def __post_init__(self):
        object.__setattr__(self, "tau_s", _scalar(self.tau_s, "tau_s"))
        object.__setattr__(self, "sigma", _scalar(self.sigma, "sigma"))
        if self.tau_s <= 0 or self.sigma < 0:
            raise ValueError("Require tau_s > 0 and sigma >= 0")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("Declare a non-empty error unit")

    def covariance(self, lag_s, *, same_segment):
        """Return covariance for a pair of samples.

        Parameters
        ----------
        lag_s : float
            Finite signed time difference in plain seconds.
        same_segment : bool
            False if an independent restart separates the samples.

        Returns
        -------
        float
            Covariance in squared model units.

        Raises
        ------
        ValueError
            For a masked, non-finite or non-real lag or a non-boolean flag.

        Examples
        --------
        >>> ExponentialNoise(10, 2, "m").covariance(0, same_segment=True)
        4.0
        """
        lag = _scalar(lag_s, "lag_s")
        if not isinstance(same_segment, (bool, np.bool_)):
            raise ValueError("same_segment must be boolean")
        if not same_segment:
            return 0.0
        distance = abs(lag) / self.tau_s
        correlation = exp(-distance)
        if self.sigma > sqrt(float_info.max) or correlation < float_info.min:
            # Apply the decay in quarters so neither the variance nor a
            # vanishing correlation has to be represented on its own.
            quarter = exp(-distance / 4)
            root = self.sigma * quarter * quarter
            return root * root
        return self.sigma * self.sigma * correlation

    def simulate(self, epochs_s, *, state, innovations=None, rng=None):
        """Generate one block, keeping only the last sample for continuation.

        Parameters
        ----------
        epochs_s : array_like, shape (n,)
            Non-empty finite times in seconds, strictly increasing in
            double precision, including across continued blocks.
        state : SerialState or None
            Pass the previous state to continue across any file boundary.
            Pass None to start at stationary variance with a fresh innovation.
        innovations : array_like, shape (n,), optional
            Finite dimensionless inputs. For simulation use independent
            zero-mean draws of unit variance. Reuse the same vector across
            models to share their driving noise. Use new draws after a reset.
        rng : numpy.random.Generator, optional
            Draw n standard normals, advancing this generator. Supply
            exactly one of innovations and rng.

        Returns
        -------
        errors : numpy.ndarray, shape (n,)
            Signed additive errors in the declared unit.
        state : SerialState
            State for the next block of this model.

        Raises
        ------
        ValueError
            For invalid times, incompatible state or invalid driving inputs.
            Supply plain numbers for times, innovations and state values.
            Quantities and masked samples are rejected before drawing.
        OverflowError
            If a simulated error overflows double precision.

        Examples
        --------
        >>> model = ExponentialNoise(1, 2, "m")
        >>> first, end = model.simulate([0], state=None, innovations=[1])
        >>> second, end = model.simulate([np.log(2)], state=end, innovations=[0])
        >>> first.tolist(), second.tolist()
        ([2.0], [1.0])
        """
        times = _vector(epochs_s, "epochs_s")
        if np.any(times[1:] <= times[:-1]):
            raise ValueError("Times must increase strictly")

        previous = None
        if state is not None:
            if not isinstance(state, SerialState) or state.model != self:
                raise ValueError("State must belong to the same model")
            previous = _scalar(state.epoch_s, "state epoch")
            error = _scalar(state.error, "state error")
            if times[0] <= previous:
                raise ValueError("Times must increase across blocks")

        if (innovations is None) == (rng is None):
            raise ValueError("Supply either innovations or rng")
        if rng is not None:
            if not isinstance(rng, np.random.Generator):
                raise ValueError("rng must be a NumPy Generator")
            draws = rng.standard_normal(times.size)
        else:
            draws = _vector(innovations, "innovations")
            if draws.shape != times.shape:
                raise ValueError("Supply one innovation per epoch")

        sigma = Fraction(self.sigma)
        errors = np.empty_like(times)
        for i, (epoch, draw) in enumerate(zip(times, draws, strict=True)):
            current = float(epoch)
            if previous is None:
                error = float(sigma * Fraction(float(draw)))
            else:
                lag = (current - previous) / self.tau_s
                if not isfinite(current - previous):
                    lag = current / self.tau_s - previous / self.tau_s
                if lag < float_info.min:
                    # At subnormal ratios the linear variance term suffices.
                    # Even the root ratio can be subnormal. Divide the
                    # normal roots exactly until sigma and the draw apply.
                    increment = Fraction(sqrt(2 * (current - previous))) / Fraction(
                        sqrt(self.tau_s)
                    )
                else:
                    # Avoid cancellation when exp(-2 lag) rounds to one.
                    increment = Fraction(sqrt(-expm1(-2 * lag)))

                decay = exp(-lag)
                if decay < float_info.min:
                    # Keep even a subnormal decay in range until applied.
                    retention = Fraction(exp(-lag / 4)) ** 4
                else:
                    retention = Fraction(decay)

                # Sum exact products of the binary coefficients. An innovation
                # larger than the float range can cancel a retained error.
                # Only the final conversion can overflow, raising OverflowError.
                retained = Fraction(error) * retention
                innovation = sigma * increment * Fraction(float(draw))
                error = float(retained + innovation)
            errors[i] = error
            previous = current
        return errors, SerialState(self, previous, error)

"""Declared spatial derivatives at fixed coordinate epochs."""

from dataclasses import dataclass, replace

from thegeodesy import u

from ._components import (
    TensorSamples,
    VectorSamples,
    _common_axes,
    _same_measurement,
    rotate,
)
from ._scalar import ScalarSamples


def _check(samples, derivative, kind, order):
    if not isinstance(derivative, kind):
        raise TypeError(f"Expected {kind.__name__}")
    rows = samples.rows if isinstance(samples, ScalarSamples) else samples.components[0]
    if (
        samples.sites is not derivative.sites
        or rows.mask != derivative.components[0].mask
    ):
        raise ValueError("Use the same site collection and mask for derivatives")
    value = rows.values.nominal
    # Restore the length factors before testing angular dimensions.
    # Pint treats rad/m and 1/m as dimensionally equivalent.
    (derivative.components[0].values * (1 * u.m**order)).to((value - value).units)


@dataclass(frozen=True, slots=True, eq=False)
class ScalarDerivatives:
    """Associate a scalar field with its available Cartesian derivatives.

    Parameters
    ----------
    samples : ScalarSamples
        Scalar values at fixed epochs.
    gradient : VectorSamples, optional
        Components ∂f/∂xᵢ in field increments per length.
    hessian : TensorSamples, optional
        Symmetric ∂²f/(∂xᵢ ∂xⱼ) in field increments per length squared.
        Use the same measurement for both copies of each mixed partial.
        All derivatives must use the same FieldSites instance, mask and
        orthonormal basis. Omitted derivatives remain unavailable.

    Raises
    ------
    TypeError, ValueError
        For incompatible supports, frames, units or mixed partials.

    Notes
    -----
    The model supplies the derivatives. Local components are projections
    of Cartesian derivatives at a point. Differentiating components along
    a varying basis would require additional terms.
    """

    samples: ScalarSamples
    gradient: VectorSamples | None = None
    hessian: TensorSamples | None = None

    def __post_init__(self):
        if not isinstance(self.samples, ScalarSamples):
            raise TypeError("Expected scalar samples")
        if self.gradient is not None:
            _check(self.samples, self.gradient, VectorSamples, 1)
        if self.hessian is not None:
            _check(self.samples, self.hessian, TensorSamples, 2)
            if self.gradient is not None:
                _common_axes(self.gradient, self.hessian)
            rows = self.hessian.components
            for i, j in ((1, 3), (2, 6), (5, 7)):
                if not _same_measurement(rows[i].values, rows[j].values):
                    raise ValueError("Hessian mixed partials must be symmetric")

    def in_frame(self, matrix, *, frame):
        """Rotate the available derivatives, keeping the scalar samples fixed.

        Parameters
        ----------
        matrix : array_like
            Exact proper rotation of shape (3, 3) or (n, 3, 3) as in
            `rotate`. Both derivative indices use the same rotation.
        frame : str
            Name of the new orthonormal basis, subject to the frame checks
            in `rotate`.

        Returns
        -------
        ScalarDerivatives
            Transformed samples with the original derivative availability.

        Raises
        ------
        TypeError, ValueError
            If the rotation or target frame is invalid.
        """
        g = self.gradient
        h = self.hessian
        if g is not None:
            g = rotate(g, matrix, frame=frame)
        if h is not None:
            transformed = rotate(h, matrix, frame=frame)
            # Reuse the upper triangle to avoid round-off asymmetry.
            h = replace(
                transformed,
                components=tuple(
                    transformed.components[i] for i in (0, 1, 2, 1, 4, 5, 2, 5, 8)
                ),
            )
        return ScalarDerivatives(self.samples, g, h)


@dataclass(frozen=True, slots=True, eq=False)
class VectorDerivatives:
    """Associate vector values with a spatial Jacobian at fixed epochs.

    Parameters
    ----------
    samples : VectorSamples
        Components in a right-handed orthonormal basis.
    jacobian : TensorSamples, optional
        Entries Jᵢⱼ = ∂vᵢ/∂xⱼ in vector units per length. Use the same
        FieldSites instance, frame and mask as the vector. Both indices
        refer to a basis held fixed at the point. Omit if unavailable.

    Raises
    ------
    TypeError, ValueError
        For incompatible samples, supports, units, frame or mask.
    """

    samples: VectorSamples
    jacobian: TensorSamples | None = None

    def __post_init__(self):
        if not isinstance(self.samples, VectorSamples):
            raise TypeError("Expected vector samples")
        if self.jacobian is not None:
            _check(self.samples, self.jacobian, TensorSamples, 1)
            _common_axes(self.samples, self.jacobian)

    def in_frame(self, matrix, *, frame):
        """Rotate the vector and its available Jacobian.

        Parameters
        ----------
        matrix : array_like
            Exact proper rotation of shape (3, 3) or (n, 3, 3) as in
            `rotate`. Both derivative indices use the same rotation.
        frame : str
            Name of the new orthonormal basis, subject to the frame checks
            in `rotate`.

        Returns
        -------
        VectorDerivatives
            Transformed samples with the original derivative availability.

        Raises
        ------
        TypeError, ValueError
            If the rotation or target frame is invalid.
        """
        j = self.jacobian
        if j is not None:
            j = rotate(j, matrix, frame=frame)
        return VectorDerivatives(rotate(self.samples, matrix, frame=frame), j)

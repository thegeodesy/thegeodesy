"""Vertical references and declared changes of height coordinates."""

from dataclasses import dataclass

import numpy as np

from thegeodesy.conventions import tide_system
from thegeodesy.geometry._position import _label
from thegeodesy.metrology import Quantity, u

from .stations import HeightAboveMark

__all__ = ["Height", "HeightOffset", "VerticalReference"]


def _length(value):
    if isinstance(value, u.Quantity):
        value = Quantity.exact(value)
    if not isinstance(value, Quantity):
        raise TypeError("Supply a scalar or vector with length units")
    length = value.to(u.m)
    # Restored records can store integers. Promote before signed arithmetic.
    values = np.asarray(length.nominal.magnitude)
    if values.dtype.kind in "iu" or (values.dtype.kind == "f" and values.itemsize < 8):
        return Quantity.from_responses(
            u.Quantity(values.astype(float), u.m), length.responses
        )
    return length


@dataclass(frozen=True, slots=True)
class VerticalReference:
    """Explain the physical meaning and zero of signed upward heights.

    Parameters
    ----------
    kind : {'ellipsoidal', 'orthometric', 'normal', 'local'}
        Ellipsoid normal coordinate, orthometric or normal height, or
        distance along the ellipsoid normal above a physical mark.
    datum : str
        Identifier of the reference realisation, including the ellipsoid
        and frame where relevant. For a local offset supply the mark ID.
    tide : str or None
        Permanent tide convention of the heights. Use None to preserve an
        unspecified convention. Equal missing declarations cannot establish
        comparability. Local offsets may omit the convention.

    Notes
    -----
    A reference describes a height. It supplies no separation model,
    station coordinates, epoch transformation or tide correction.
    """

    kind: str
    datum: str
    tide: str | None

    def __post_init__(self):
        if not isinstance(self.kind, str) or self.kind not in (
            "ellipsoidal",
            "orthometric",
            "normal",
            "local",
        ):
            raise ValueError("Unsupported height type")
        _label(self.datum)
        if self.tide is not None:
            tide = tide_system(self.tide)
            if tide not in ("zero-tide", "mean-tide", "tide-free"):
                raise ValueError("Specify a known permanent tide system or None")
            object.__setattr__(self, "tide", tide)

    def _check(self):
        if self.kind != "local" and self.tide is None:
            raise ValueError("Unspecified height tide system")


@dataclass(frozen=True, slots=True, eq=False)
class Height:
    """A height or ordered vector of heights in one vertical reference.

    Parameters
    ----------
    values : Quantity or pint.Quantity
        Scalar or one-dimensional signed lengths, positive upwards.
        Stored in metres. Plain lengths are exact. A metrology quantity
        retains known and unknown sources.
    reference : VerticalReference
        Height type, datum and tide convention common to all samples.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.referencing.heights import Height, VerticalReference
    >>> local = Height(125*u.cm, VerticalReference("local", "A1", None))
    >>> float(local.above_mark().height.nominal.m_as(u.m))
    1.25
    """

    values: Quantity
    reference: VerticalReference

    def __post_init__(self):
        if not isinstance(self.reference, VerticalReference):
            raise TypeError("Specify a vertical reference")
        object.__setattr__(self, "values", _length(self.values))

    def above_mark(self):
        """Return a scalar HeightAboveMark, rejecting other references or vectors."""
        if self.reference.kind != "local" or self.values.nominal.shape:
            raise ValueError("Supply a scalar local height")
        return HeightAboveMark(self.reference.datum, self.values)

    def difference(self, start):
        """Return this height minus the start height in metres.

        Supply a Height in the same reference with matching shape and
        ordered samples. Raise ValueError for ambiguous comparisons.
        """
        self.reference._check()
        if (
            not isinstance(start, Height)
            or self.reference != start.reference
            or self.values.nominal.shape != start.values.nominal.shape
        ):
            raise ValueError("Check height type, datum, tide system and shape")
        return self.values - start.values


@dataclass(frozen=True, slots=True, eq=False)
class HeightOffset:
    """Apply an externally determined vertical separation at supplied samples.

    Parameters
    ----------
    source, target : VerticalReference
        Distinct fully specified start and end references. A change of
        tide system must be included in the supplied separation.
    delta : Quantity or pint.Quantity
        Target minus source height in length units, stored in metres.
        Supply one value per sample in the same order as the heights.
    model : str
        Source of the separation, including the edition and applicable
        epoch where needed. Check coverage before use.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.referencing.heights import Height, HeightOffset, VerticalReference
    >>> h = VerticalReference("ellipsoidal", "frame A", "zero tide")
    >>> H = VerticalReference("orthometric", "datum B", "zero tide")
    >>> offset = HeightOffset(h, H, -25*u.m, "test separation")
    >>> float(offset.apply(Height(105*u.m, h)).values.nominal.m_as(u.m))
    80.0
    """

    source: VerticalReference
    target: VerticalReference
    delta: Quantity
    model: str

    def __post_init__(self):
        for ref in (self.source, self.target):
            if not isinstance(ref, VerticalReference):
                raise TypeError("Specify both vertical references")
            ref._check()
        if self.source == self.target:
            raise ValueError("Supply distinct vertical references")
        _label(self.model)
        object.__setattr__(self, "delta", _length(self.delta))

    def apply(self, height):
        """Return a Height after adding the signed separation once.

        Supply a Height at the same samples. Reject a different source
        reference or shape with ValueError. Shared errors combine with sign.
        """
        if (
            not isinstance(height, Height)
            or height.reference != self.source
            or height.values.nominal.shape != self.delta.nominal.shape
        ):
            raise ValueError("Incompatible height source or sample shape")
        return Height(height.values + self.delta, self.target)

    def reversed(self):
        """Return the inverse change at the same samples and epoch."""
        return HeightOffset(self.target, self.source, -self.delta, self.model)

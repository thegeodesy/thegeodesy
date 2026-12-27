"""Scientific constants and explicitly declared reference conventions."""

from . import constants

__all__ = ["constants", "tide_system"]


def tide_system(label: str) -> str:
    """Normalize a declared permanent tide system without changing observations.

    Parameters
    ----------
    label : str
        Nonempty declaration from a source record. Recognized labels accept
        spaces or hyphens and any letter case.

    Returns
    -------
    str
        The canonical spelling 'mean-tide', 'zero-tide' or 'tide-free'.
        Other declarations retain their spelling after trimming surrounding
        whitespace. No tide system is inferred or correction applied.

    Raises
    ------
    ValueError
        If the declaration is missing, blank or not a string.

    Examples
    --------
    >>> from thegeodesy.conventions import tide_system
    >>> tide_system("Zero Tide")
    'zero-tide'
    >>> tide_system("Undocumented")
    'Undocumented'
    """
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Expected a nonempty tide_system")
    label = label.strip()
    name = label.lower().replace(" ", "-")
    return name if name in {"zero-tide", "mean-tide", "tide-free"} else label

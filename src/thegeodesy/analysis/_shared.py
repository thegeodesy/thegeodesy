"""Align labelled observation blocks in their displayed numerical units."""

from collections.abc import Mapping, Set

import numpy as np

from ._huber import _partition

_DEFAULT = object()


def _ordered(items, name):
    if isinstance(items, str | bytes | Mapping | Set) or np.ma.isMaskedArray(items):
        raise TypeError(f"Supply ordered {name}")
    return tuple(items)


def labelled_inputs(blocks, groups, cutoff, sources, units):
    """Validate row and basis identities before allocating dense columns."""
    from thegeodesy.data import ObservationVector
    from thegeodesy.metrology import Source

    blocks = _ordered(blocks, "observation blocks")
    if not blocks or not all(isinstance(b, ObservationVector) for b in blocks):
        raise TypeError("Supply one or more ObservationVector blocks")
    if any(any(b.mask) for b in blocks):
        raise ValueError("Supply active observations only")
    ids = tuple(key for b in blocks for key in b.ids)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate observation IDs across blocks")
    if not isinstance(groups, Mapping) or set(groups) != set(ids):
        raise ValueError("Group keys must match observation IDs exactly")
    labels = tuple(groups[key] for key in ids)
    if cutoff is _DEFAULT:
        if len(set(labels)) != len(ids):
            raise ValueError("Supply an explicit cutoff for multi-row groups")
        cutoff = 1.345
    partition = _partition(labels, len(ids), cutoff)
    if units is not None:
        if not isinstance(units, Mapping) or set(units) != set(ids):
            raise ValueError("Unit keys must match observation IDs exactly")
        for block in blocks:
            unit = block.values.nominal.units
            if any(
                not isinstance(units[key], type(unit)) or units[key] != unit
                for key in block.ids
            ):
                raise ValueError("Expected the displayed unit for each observation")

    sources = _ordered(sources, "sources")
    if not all(isinstance(s, Source) for s in sources):
        raise TypeError("Expected Source objects")
    if len({s.key for s in sources}) != len(sources):
        raise ValueError("Supply distinct source identities")
    budgets = [b.values.responses for b in blocks]
    definitions = {}
    for budget in budgets:
        for source, matrix in budget.items():
            definition = source, matrix.shape[1]
            if definitions.setdefault(source.key, definition) != definition:
                raise ValueError("Conflicting source definition or basis width")
    columns = {}
    width = 0
    for source in sources:
        if (
            not source.known
            or source.key not in definitions
            or definitions[source.key][0] != source
        ):
            raise ValueError("Shared sources must be present, consistent and known")
        size = definitions[source.key][1]
        columns[source] = slice(width, width + size)
        width += size

    effects = np.zeros((len(ids), width))
    start = 0
    for block, budget in zip(blocks, budgets, strict=True):
        stop = start + len(block.ids)
        for source, matrix in budget.items():
            if source in columns:
                effects[start:stop, columns[source]] = matrix.toarray()
        start = stop
    values = np.concatenate([b.values.nominal.magnitude for b in blocks])
    return values, partition, effects if width else None

"""The query classes: no filter, a range filter at four selectivities and a random-label filter at the same four.

- range_<pct>:  id < round(rows * pct / 100). The passing rows are the first pct% in insertion order (contiguous).
- rand_<pct>:   label < t, with t = pct * 100 (1, 10, 100, 1000). label is an int16 per row drawn so that exactly
                t / 10,000 of the rows pass, scattered uniformly (scripts/setup_data.py).
"""
PCTS = ['0.01', '0.1', '1.0', '10.0']
CLASSES = ['none'] + [f'range_{p}' for p in PCTS] + [f'rand_{p}' for p in PCTS]
FILTERED = CLASSES[1:]
LABEL_T = {'0.01': 1, '0.1': 10, '1.0': 100, '10.0': 1000}


def filter_of(cls, rows):
    """(column, threshold) of a class, or None for `none`: the predicate is `column < threshold`."""
    if cls == 'none':
        return None
    kind, pct = cls.split('_')
    if kind == 'range':
        return 'id', int(round(rows * float(pct) / 100))
    return 'label', LABEL_T[pct]


def predicate(flt):
    """The predicate as SQL (also what Lance's filter= takes), or ''."""
    return f'{flt[0]} < {flt[1]}' if flt else ''


def where(flt, keyword=' WHERE '):
    return f'{keyword}{predicate(flt)}' if flt else ''


def passes(flt, ids, labels):
    """Boolean mask of the rows (ids, their labels) that pass the filter."""
    import numpy as np
    if flt is None:
        return np.ones(len(ids), dtype=bool)
    return (ids if flt[0] == 'id' else labels) < flt[1]

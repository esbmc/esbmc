"""Operational model for operator.

Only index() is modelled, for int and bool arguments; an object with
__index__ is not.
"""


def index(a) -> int:
    """Return a as an int; anything else raises TypeError."""
    if not isinstance(a, int):
        raise TypeError("operator.index() argument is not an integer")
    return int(a)

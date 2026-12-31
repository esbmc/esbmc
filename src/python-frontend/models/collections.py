# Operational model for collections module
# pylint: disable=function-redefined  # intentional stdlib shadow for ESBMC models
# pylint: disable=keyword-arg-before-vararg,unused-argument,undefined-variable
# defaultdict's signature is pinned: callers in regression/python/
# (e.g. github_3841_*) pass `default_factory` positionally as in
# `defaultdict(int)`, so it must come first; and the no-arg form
# `defaultdict()` is recognised by preprocessor.py:_get_defaultdict_factory,
# so the default value cannot be removed. *args / **kwargs are part of
# the API contract; the body silently ignores them by design (see the
# docstring below for the verification approximation).

from typing import Any, Optional


def defaultdict(default_factory: Optional[Any] = None, *args, **kwargs) -> dict:
    """
    Create a defaultdict - modeled as a plain dict for verification purposes.

    Approximations:
    - The default_factory is tracked by the preprocessor and used to insert
      missing-key defaults; it is not stored on the dict object itself.
    - Initial data passed as a positional mapping or iterable (*args) and any
      keyword arguments (**kwargs) are accepted but silently ignored. Pre-populated
      defaultdicts are not modeled; only keys written explicitly in the program
      will be present in the verification model.
    """
    return {}


def deque(iterable: list[int] = None, maxlen: int = -1) -> list[int]:
    """collections.deque(iterable=()) — modelled as a plain list.

    Approximation: deque is treated as a list backing store, exposing the
    same `append` / `pop` / `__len__` / subscript surface that the
    frontend already supports for lists. The FIFO front operations
    `popleft()` and `appendleft(x)` are modelled as `pop(0)` / `insert(0, x)`
    in the list-method handler. `extendleft` and the `maxlen` rollover are
    still NOT modelled.
    """
    if iterable is None:
        return []
    result: list[int] = []
    i: int = 0
    n: int = len(iterable)
    while i < n:
        result.append(iterable[i])
        i = i + 1
    return result


def OrderedDict(*args, **kwargs) -> dict:
    """collections.OrderedDict — modelled as a plain dict.

    Insertion order is already preserved by the dict model, so the
    OrderedDict-specific methods (`move_to_end`) are the only divergence;
    `popitem` is already available via the dict interface.
    """
    return {}


class Counter:
    """Simplified Counter model: maps (int, int) keys to integer counts."""

    def __init__(self, iterable: list = None) -> None:
        """Initialize an empty counter with no recorded keys.

        Counting the elements of an iterable or mapping is not modelled, so a
        call with a non-empty one is refused rather than starting empty
        (#10879). An empty one gives an empty counter.
        """
        __ESBMC_assert(iterable is None or len(iterable) == 0,
                       "Counter with a non-empty argument is not modelled")
        self.data: dict[tuple[int, int], int]
        self.data = {}
        self.count: int = 0

    def __getitem__(self, key: tuple[int, int]) -> int:
        """Return the count for *key*, or 0 if *key* has not been recorded."""
        try:
            return self.data[key]
        except KeyError:
            return 0

    def __setitem__(self, key: tuple[int, int], value: int) -> None:
        """Set the count for *key*, tracking unique-key arrivals via ``count``."""
        try:
            self.data[key]
        except KeyError:
            self.count = self.count + 1
        self.data[key] = value

    # The frontend is monomorphic, so a str or int key gets its own copy of
    # __getitem__ / __setitem__; python_converter::keyed_dunder_name picks it
    # from the key's type at the subscript (#10501).
    def __getitem_str__(self, key: str) -> int:
        """``__getitem__`` for a str key."""
        try:
            return self.data[key]
        except KeyError:
            return 0

    def __setitem_str__(self, key: str, value: int) -> None:
        """``__setitem__`` for a str key."""
        try:
            self.data[key]
        except KeyError:
            self.count = self.count + 1
        self.data[key] = value

    def __getitem_int__(self, key: int) -> int:
        """``__getitem__`` for an int key."""
        try:
            return self.data[key]
        except KeyError:
            return 0

    def __setitem_int__(self, key: int, value: int) -> None:
        """``__setitem__`` for an int key."""
        try:
            self.data[key]
        except KeyError:
            self.count = self.count + 1
        self.data[key] = value

    def values(self) -> list[int]:
        """Return all recorded counts."""
        return self.data.values()

    def keys(self) -> list[tuple[int, int]]:
        """Return all recorded keys."""
        return self.data.keys()

    def items(self) -> list[tuple[tuple[int, int], int]]:
        """Return all recorded (key, count) pairs."""
        return self.data.items()

    def update(self, iterable: list[tuple[int, int]] = None) -> None:
        """Counter.update with no argument leaves the counts unchanged.

        Adding counts from an iterable or mapping is not modelled. Keyword
        arguments are refused at conversion.
        """
        __ESBMC_assert(iterable is None, "Counter.update with an argument is not modelled")

    def clear(self) -> None:
        """Remove every recorded key."""
        self.data = {}
        self.count = 0

    def __contains__(self, key: tuple[int, int]) -> bool:
        """Return whehter key has been recorded."""
        return key in self.data

    def __bool__(self) -> bool:
        """Return True iff at least one key has been recorded."""
        return self.count != 0

    def most_common(self, n: int = 1) -> list[tuple[int, int]]:
        """Counter.most_common is not modelled — reject with a clear assertion.

        CPython returns up to ``n`` ``(elem, count)`` pairs sorted by
        count descending. ESBMC's Counter model does not track which key
        maps to which count, so the CPython contract cannot be honoured.
        Rather than silently returning a lossy approximation (which
        caused issue #4665 by misleading callers that wrote
        ``c.most_common(n)[i][j]``), this method fires a verification
        assertion as soon as it is reached. Programs that need counts
        without keys should iterate ``Counter.data`` directly.

        The return type ``list[tuple[int, int]]`` is kept matching
        CPython's API surface so the frontend can type-check
        subscript-of-subscript expressions cleanly before the assertion
        fires — otherwise callers see the cryptic "Unsupported
        comparison with unresolved operand type" frontend error
        instead of the assertion message.
        """
        __ESBMC_assert(
            False,
            "Counter.most_common is not modelled (issue #4665) — "
            "iterate Counter.data directly to inspect counts and keys",
        )
        placeholder: tuple[int, int] = (0, 0)
        return [placeholder]

# Operational model for the array module.
# Only the integer typecodes are modelled: an array is a list of ints whose
# every store is range-checked against its typecode, as CPython does.
from typing import Any


def _bounds(typecode: str) -> tuple[int, int]:
    if typecode == "b":
        return (-128, 127)
    if typecode == "B":
        return (0, 255)
    if typecode == "h":
        return (-32768, 32767)
    if typecode == "H":
        return (0, 65535)
    if typecode == "i":
        return (-2147483648, 2147483647)
    if typecode == "I":
        return (0, 4294967295)
    if typecode == "l" or typecode == "q":
        return (-9223372036854775807 - 1, 9223372036854775807)
    if typecode == "L" or typecode == "Q":
        # The upper bound is the model's int range, not 2**64 - 1.
        return (0, 9223372036854775807)
    __ESBMC_assert(typecode != "f" and typecode != "d" and typecode != "u" and typecode != "w",
                   "array.array with a float or unicode typecode is not modelled")
    raise ValueError("bad typecode (must be b, B, u, w, h, H, i, I, l, L, q, Q, f or d)")


def _slice_index(i: int, n: int) -> int:
    """A slice bound clamped to [0, n] as Python clamps it."""
    if i < 0:
        i = i + n
        if i < 0:
            return 0
    if i > n:
        return n
    return i


class array:

    def __init__(self, typecode: str, initializer: list[int] = None) -> None:
        bounds: tuple[int, int] = _bounds(typecode)
        self.typecode: str = typecode
        self.low: int = bounds[0]
        self.high: int = bounds[1]
        self.items: list[int] = []
        if initializer is not None:
            for v in initializer:
                self.append(v)

    def _check(self, v: int) -> None:
        if v < self.low:
            raise OverflowError("value out of range for array typecode")
        if v > self.high:
            raise OverflowError("value out of range for array typecode")

    def append(self, v: int) -> None:
        self._check(v)
        self.items.append(v)

    def __len__(self) -> int:
        return len(self.items)

    def __bool__(self) -> bool:
        return len(self.items) != 0

    def __getitem__(self, i: int) -> int:
        return self.items[i]

    def __setitem__(self, i: int, v: int) -> None:
        self._check(v)
        self.items[i] = v

    # a[lo:hi] and a[lo:hi] = b; the frontend routes a step-less slice here.
    def __getitem_slice__(self, lo: int, hi: int) -> "array":
        result: array = array(self.typecode)
        n: int = len(self.items)
        start: int = _slice_index(lo, n)
        for i in range(start, max(start, _slice_index(hi, n))):
            result.items.append(self.items[i])
        return result

    def __setitem_slice__(self, lo: int, hi: int, v: "array") -> None:
        if v.typecode != self.typecode:
            raise TypeError("bad argument type for built-in operation")
        n: int = len(self.items)
        start: int = _slice_index(lo, n)
        stop: int = max(start, _slice_index(hi, n))
        items: list[int] = []
        for i in range(start):
            items.append(self.items[i])
        for x in v.items:
            items.append(x)
        for i in range(stop, n):
            items.append(self.items[i])
        self.items = items

    def __mul__(self, n: int) -> "array":
        result: array = array(self.typecode)
        for _ in range(n):
            for v in self.items:
                result.items.append(v)
        return result

    def tolist(self) -> list[int]:
        return self.items.copy()


class _double_array:
    """array.array("d", ...); the preprocessor routes such calls here."""

    def __init__(self, typecode: str, initializer: list[float] = None) -> None:
        self.typecode: str = typecode
        self.items: list[float] = []
        if initializer is not None:
            for v in initializer:
                self.append(v)

    def append(self, v: float) -> None:
        self.items.append(float(v))

    def __getitem__(self, i: int) -> float:
        return self.items[i]

    def __len__(self) -> int:
        return len(self.items)

    def __bool__(self) -> bool:
        return len(self.items) != 0

    def __setitem__(self, i: int, v: float) -> None:
        self.items[i] = float(v)

    def __getitem_slice__(self, lo: int, hi: int) -> "_double_array":
        result: _double_array = _double_array(self.typecode)
        n: int = len(self.items)
        start: int = _slice_index(lo, n)
        for i in range(start, max(start, _slice_index(hi, n))):
            result.items.append(self.items[i])
        return result

    def __setitem_slice__(self, lo: int, hi: int, v: "_double_array") -> None:
        n: int = len(self.items)
        start: int = _slice_index(lo, n)
        stop: int = max(start, _slice_index(hi, n))
        items: list[float] = []
        for i in range(start):
            items.append(self.items[i])
        for x in v.items:
            items.append(x)
        for i in range(stop, n):
            items.append(self.items[i])
        self.items = items

    def __mul__(self, n: int) -> "_double_array":
        result: _double_array = _double_array(self.typecode)
        for _ in range(n):
            for v in self.items:
                result.items.append(v)
        return result

    def tolist(self) -> list[float]:
        return self.items.copy()

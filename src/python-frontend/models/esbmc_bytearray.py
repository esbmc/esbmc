"""Operational model for the bytearray builtin: a list of ints whose every
store is range-checked, raising ValueError outside range(0, 256) as CPython
does. preprocessor/bytearray_lowering.py routes the modelled constructor forms
here and refuses the others."""


def _check_byte(v: int) -> None:
    if v < 0 or v > 255:
        raise ValueError("byte must be in range(0, 256)")


class ESBMC_bytearray:

    def __init__(self, values: list[int]) -> None:
        self.items: list[int] = []
        for v in values:
            self.append(v)

    def append(self, v: int) -> None:
        _check_byte(v)
        self.items.append(v)

    def extend(self, values: list[int]) -> None:
        for v in values:
            self.append(v)

    def pop(self) -> int:
        return self.items.pop()

    def __len__(self) -> int:
        return len(self.items)

    def __bool__(self) -> bool:
        return len(self.items) != 0

    def __getitem__(self, i: int) -> int:
        return self.items[i]

    def __setitem__(self, i: int, v: int) -> None:
        _check_byte(v)
        self.items[i] = v

    def __contains__(self, v: int) -> bool:
        _check_byte(v)
        return v in self.items

    def __eq__(self, other: "ESBMC_bytearray") -> bool:
        return self.items == other.items


def ESBMC_bytearray_zeros(n: int) -> ESBMC_bytearray:
    if n < 0:
        raise ValueError("negative count")
    values: list[int] = []
    i: int = 0
    while i < n:
        values.append(0)
        i = i + 1
    return ESBMC_bytearray(values)

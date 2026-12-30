"""Operational models for isspace, the search methods of bytes and `in`. The str
models read NUL-terminated chars, which a bytes object is not.
preprocessor/bytes_lowering.py routes the calls here with both bounds given."""


def _bound(i: int, n: int) -> int:
    if i < 0:
        i = i + n
        if i < 0:
            i = 0
    return i


def _matches(data: bytes, sub: bytes, at: int) -> bool:
    m: int = len(sub)
    j: int = 0
    while j < m:
        if data[at + j] != sub[j]:
            return False
        j = j + 1
    return True


def ESBMC_bytes_find(data: bytes, sub: bytes, start: int, end: int) -> int:
    n: int = len(data)
    last: int = min(_bound(end, n), n) - len(sub)
    i: int = _bound(start, n)
    while i <= last:
        if _matches(data, sub, i):
            return i
        i = i + 1
    return -1


def ESBMC_bytes_rfind(data: bytes, sub: bytes, start: int, end: int) -> int:
    n: int = len(data)
    first: int = _bound(start, n)
    i: int = min(_bound(end, n), n) - len(sub)
    while i >= first:
        if _matches(data, sub, i):
            return i
        i = i - 1
    return -1


def ESBMC_bytes_index(data: bytes, sub: bytes, start: int, end: int) -> int:
    i: int = ESBMC_bytes_find(data, sub, start, end)
    if i < 0:
        raise ValueError("subsection not found")
    return i


def ESBMC_bytes_rindex(data: bytes, sub: bytes, start: int, end: int) -> int:
    i: int = ESBMC_bytes_rfind(data, sub, start, end)
    if i < 0:
        raise ValueError("subsection not found")
    return i


def ESBMC_bytes_count(data: bytes, sub: bytes, start: int, end: int) -> int:
    n: int = len(data)
    m: int = len(sub)
    last: int = min(_bound(end, n), n) - m
    i: int = _bound(start, n)
    total: int = 0
    while i <= last:
        if _matches(data, sub, i):
            total = total + 1
            i = i + max(m, 1)
        else:
            i = i + 1
    return total


def ESBMC_bytes_startswith(data: bytes, sub: bytes, start: int, end: int) -> bool:
    n: int = len(data)
    first: int = _bound(start, n)
    return first <= min(_bound(end, n), n) - len(sub) and _matches(data, sub, first)


def ESBMC_bytes_endswith(data: bytes, sub: bytes, start: int, end: int) -> bool:
    n: int = len(data)
    last: int = min(_bound(end, n), n) - len(sub)
    return _bound(start, n) <= last and _matches(data, sub, last)


def ESBMC_bytes_contains(data: bytes, sub: bytes) -> bool:
    return ESBMC_bytes_find(data, sub, 0, len(data)) >= 0


def ESBMC_bytes_contains_int(data: bytes, value: int) -> bool:
    if value < 0 or value > 255:
        raise ValueError("byte must be in range(0, 256)")
    n: int = len(data)
    i: int = 0
    while i < n:
        if data[i] == value:
            return True
        i = i + 1
    return False


def ESBMC_bytes_isspace(data: bytes) -> bool:
    n: int = len(data)
    i: int = 0
    while i < n:
        if data[i] != 32 and (data[i] < 9 or data[i] > 13):
            return False
        i = i + 1
    return n > 0

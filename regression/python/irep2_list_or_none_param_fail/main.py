from typing import Optional


def size_pep604(xs: list | None) -> int:
    if xs is None:
        return 0
    return len(xs)


def size_optional(xs: Optional[list]) -> int:
    if xs is None:
        return 0
    return len(xs)


def size_quoted(xs: "list | None") -> int:
    if xs is None:
        return 0
    return len(xs)


assert size_pep604([1, 2, 3]) == 3
assert size_optional([1, 2]) == 2
assert size_quoted([1]) == 0
assert size_pep604(None) + size_optional(None) + size_quoted(None) == 0

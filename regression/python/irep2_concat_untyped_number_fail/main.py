from typing import Any


def append_mark(x: Any) -> int:
    try:
        y = x + "!"
    except TypeError:
        return 1
    return 0


def prepend_mark(x: Any) -> int:
    try:
        y = "!" + x
    except TypeError:
        return 2
    return 0


assert append_mark(3) + prepend_mark(3) == 0

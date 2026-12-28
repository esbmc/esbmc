# Each form of import of a def named like a builtin runs that def (#12900).
before = max(1, 2)

from other import *
from lib import abs as magnitude
from lib import len, max, twice
from again import min


def pow(v: int, w: int) -> int:
    return 1


assert pow(2, 3) == 1
from lib import pow


def nested() -> int:
    from lib import ord
    return ord("a")


def shadowed(max: int) -> int:
    return max


assert before == 2
assert magnitude(-3) == 7
assert len([1, 2]) == 9
assert max(1, 2) == 0
assert twice(1) == 14
assert min(3, 4) == 11
assert round(2.5) == 12
assert pow(2, 3) == 13
assert nested() == 14
assert ord("a") == 97
assert shadowed(5) == 5

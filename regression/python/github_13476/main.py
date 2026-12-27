# #13476: a function annotated Any returns an int or a str.
from typing import Any


def pick(k: int) -> Any:
    if k == 0:
        return 1
    return "a"


xs = [pick(0)]
assert pick(1) not in xs
assert pick(0) in xs
assert pick(1) == "a"
assert pick(0) + 1 == 2

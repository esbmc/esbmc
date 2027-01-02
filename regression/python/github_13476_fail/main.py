# #13476: the str that a function annotated Any returns is not the int.
from typing import Any


def pick(k: int) -> Any:
    if k == 0:
        return 1
    return "a"


xs = [pick(0)]
assert pick(1) in xs

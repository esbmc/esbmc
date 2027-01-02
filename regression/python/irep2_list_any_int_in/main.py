from typing import Any

def check(x: Any) -> bool:
    nums = [1, 2, 3]
    return x in nums

assert check(2)
assert not check(5)

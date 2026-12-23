def size(c: bool) -> int:
    x = 5
    if c:
        x = [1, 2]
        return len(x)
    return x * 2


def bigger(c: bool) -> bool:
    x = 5
    if c:
        x = [1]
        return False
    return x > 3


assert size(True) == 2
assert size(False) == 10
assert bigger(False)
assert not bigger(True)

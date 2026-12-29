def size(a) -> int:
    if isinstance(a, list):
        return 100
    return 0


assert size(0) == 0
assert size([1, 2]) == 0

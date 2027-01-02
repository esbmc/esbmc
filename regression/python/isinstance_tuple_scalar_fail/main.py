def is_sequence(axis) -> bool:
    return isinstance(axis, (tuple, list))


n: int = 0
assert not is_sequence(3)
assert isinstance(n, tuple)

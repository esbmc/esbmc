def is_seq(a) -> bool:
    return isinstance(a, (tuple, list))


assert not is_seq(3)
assert not is_seq([1, 2])

def is_sequence(axis) -> bool:
    return isinstance(axis, (tuple, list))


n: int = 0
x: float = 1.5
b: bool = True
s: str = "ab"
assert not isinstance(n, tuple)
assert not isinstance(x, tuple)
assert not isinstance(b, tuple)
assert not isinstance(s, tuple)
assert not is_sequence(3)

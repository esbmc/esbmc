x = 2**70
assert isinstance(x, int)
assert not isinstance(x, float)
assert isinstance(-(2**100), int)

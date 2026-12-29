n: int = 2**70
x: float = 0.1
big = {1: n}[1]
assert big == 2**70
real = {1: x}[1]
assert real == 0.1
assert (real + 1.0) * 2.0 > 2.0

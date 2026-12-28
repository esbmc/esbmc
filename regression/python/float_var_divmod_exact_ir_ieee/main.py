import math

x: float = 1.0
y: float = 0.1
assert x % y == 1.0 % 0.1
assert x // y == 9.0
assert divmod(x, y) == (9.0, 0.09999999999999995)

big: float = 1e17
assert big % 3.0 == 1.0

neg: float = -5.0
assert neg % 1e300 == 1e300
assert neg // 1e300 == -1.0
assert neg % 2.0 == 1.0
assert neg // 2.0 == -3.0

four: float = 4.0
assert math.copysign(1.0, four % -2.0) == -1.0
zero: float = 0.0
assert math.copysign(1.0, zero // -2.0) == -1.0

import math

assert 1.0 % 0.1 == 0.09999999999999995
assert 1.0 // 0.1 == 9.0
assert divmod(1.0, 0.1) == (9.0, 0.09999999999999995)
assert 1e17 % 3.0 == 1.0
assert 5.0 % 1e300 == 5.0
assert -5.0 % 1e300 == 1e300
assert -5.0 // 1e300 == -1.0
assert -7.5 % 2.0 == 0.5
assert math.copysign(1.0, 4.0 % -2.0) == -1.0
assert math.copysign(1.0, 0.0 // -2.0) == -1.0

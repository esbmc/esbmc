import math

inf = float("inf")
# The floats below a power of two are half as far apart as those above it.
assert math.nextafter(1.0, 0.0) == 0.9999999999999999
assert math.nextafter(-1.0, 0.0) == -0.9999999999999999
assert math.nextafter(1.0, 2.0) == 1.0000000000000002
assert math.nextafter(1.5, 0.0) == 1.4999999999999998
assert math.nextafter(inf, 0.0) == 1.7976931348623157e308
assert math.nextafter(5e-324, 1.0) == 1e-323
assert math.copysign(1.0, math.nextafter(-5e-324, 1.0)) == -1.0
assert math.copysign(1.0, math.nextafter(0.0, -0.0)) == -1.0

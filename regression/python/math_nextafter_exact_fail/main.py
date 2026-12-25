import math

# CPython gives 0.9999999999999999.
assert math.nextafter(1.0, 0.0) == 0.9999999999999998

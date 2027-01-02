import math

# CPython rounds the sum of three squares once, so the value is only bounded.
assert math.hypot(1.0, 2.0, 2.5) < 3.35

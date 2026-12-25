import math

# No finite float is close to an infinity.
assert math.isclose(float("inf"), 1.0)

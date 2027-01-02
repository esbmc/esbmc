import math

# The ulp of a NaN is a NaN.
assert math.ulp(float("nan")) == 1.1102230246251565e-16

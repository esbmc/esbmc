import math

# The math model's ulp reaches fabs, frexp and ldexp only through its own
# body: they are converted although the program never names them.
assert math.ulp(1.0) == 2.220446049250313e-16
assert math.ulp(8.0) == 1.7763568394002505e-15

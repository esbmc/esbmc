# The exact sum is 1.0, which a compensated sum loses.
import math

assert math.fsum([1e100, 1.0, -1e100]) == 0.0

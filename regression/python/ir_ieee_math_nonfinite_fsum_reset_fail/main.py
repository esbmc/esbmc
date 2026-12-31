# An infinity drops the partial sums, so math.fsum returns it here.
import math

values: list[float] = [1e308, float("inf"), 1e308]
assert math.fsum(values) != float("inf")

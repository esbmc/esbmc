# math.modf and math.fsum of infinities, NaN, signed zeros and large values.
import math

inf: float = float("inf")
nan: float = float("nan")

frac, whole = math.modf(-inf)
assert whole == -inf
assert frac == 0.0 and math.copysign(1.0, frac) == -1.0

frac2, whole2 = math.modf(-0.5)
assert frac2 == -0.5
assert whole2 == 0.0 and math.copysign(1.0, whole2) == -1.0

frac3, whole3 = math.modf(1e20)
assert frac3 == 0.0 and whole3 == 1e20

infinite: list[float] = [inf, 1.0, 1.0]
assert math.fsum(infinite) == inf

undefined: list[float] = [nan, inf]
assert math.isnan(math.fsum(undefined))

cancelled: bool = False
opposite: list[float] = [inf, -inf]
try:
    math.fsum(opposite)
except ValueError:
    cancelled = True
assert cancelled

overflowed: bool = False
large: list[float] = [1e308, 1e308, -1e308]
try:
    math.fsum(large)
except OverflowError:
    overflowed = True
assert overflowed

between: list[float] = [1e308, inf, 1e308]
assert math.fsum(between) == inf

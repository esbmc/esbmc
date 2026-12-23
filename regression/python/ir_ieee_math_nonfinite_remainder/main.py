# math functions of infinities, NaN and signed zeros, as CPython defines them.
import math

inf: float = float("inf")
nan: float = float("nan")
zero: float = 0.0


def fmod_raises(x: float, y: float) -> bool:
    try:
        math.fmod(x, y)
    except ValueError:
        return True
    return False


def remainder_raises(x: float, y: float) -> bool:
    try:
        math.remainder(x, y)
    except ValueError:
        return True
    return False


assert fmod_raises(inf, 1.0)
assert fmod_raises(1.0, zero)
assert not fmod_raises(nan, zero)
assert not fmod_raises(inf, nan)
assert math.fmod(5.0, inf) == 5.0

assert remainder_raises(-inf, 1.0)
assert remainder_raises(1.0, zero)
assert not remainder_raises(nan, zero)
assert not remainder_raises(inf, nan)

# fmod keeps its value as an argument and in a loop test.
assert math.copysign(1.0, math.fmod(-5.0, 3.0)) == -1.0
assert math.sqrt(math.fmod(7.0, 3.0)) == 1.0
divisor: float = 1.0
while math.fmod(3.0, divisor) == 0.0:
    divisor = divisor + 1.0
assert divisor == 2.0

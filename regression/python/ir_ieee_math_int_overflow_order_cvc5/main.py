# Every argument is evaluated before the first is converted to a float.
import math

a = 2**400
big = a * a * a
n = big


def fail() -> float:
    raise ValueError("x")


def rebind() -> float:
    global n
    n = 4
    return 2.0


def outcome(k: int, m: int, z: int) -> int:
    try:
        if k == 0:
            y = math.fmod(m, fail())
        elif k == 1:
            y = math.atan2(m, fail())
        elif k == 2:
            b = math.isclose(m, fail())
        else:
            q = divmod(m, 1 / z)
    except OverflowError:
        return 1
    except ValueError:
        return 2
    except ZeroDivisionError:
        return 3
    return 0


for i in range(3):
    assert outcome(i, big, 1) == 2
assert outcome(3, big, 0) == 3
assert outcome(3, big, 1) == 1
assert math.copysign(rebind(), n) == 2.0

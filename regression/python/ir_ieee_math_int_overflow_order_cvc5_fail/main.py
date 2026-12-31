# n is converted after g() has rebound it.
import math

a = 2**400
n = 1


def g() -> float:
    global n
    n = a * a * a
    return 2.0


y = math.copysign(g(), n)
assert y == 2.0

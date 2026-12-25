# These convert an int argument to a float; floor and log do not.
import math

a = 2**400
big = a * a * a


def raises(k: int, n: int) -> bool:
    try:
        if k == 0:
            y = math.fabs(n)
        elif k == 1:
            y = math.copysign(1.0, n)
        elif k == 2:
            y = math.copysign(n, 1.0)
        elif k == 3:
            y = math.degrees(n)
        elif k == 4:
            b = math.isinf(n)
        elif k == 5:
            q = divmod(n, 0.0)
        elif k == 6:
            q = divmod(1.0, n)
        elif k == 7:
            y = math.atan(n)
        else:
            i = math.floor(n)
    except OverflowError:
        return True
    return False


for i in range(8):
    assert raises(i, big)
assert not raises(8, 2**400)
assert not raises(0, 2**400)
assert not raises(1, 2**400)
assert not raises(3, 7)
assert not raises(4, 2**400)
assert math.log(big) > 0.0

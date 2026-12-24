# An import that no read of the name follows, or that is rebound, is no error (#12900).
def f() -> int:
    try:
        from lib import abs
    except ImportError:
        pass
    return 1


from lib import *
from again import *

assert f() == 1
assert abs(-3) == 8

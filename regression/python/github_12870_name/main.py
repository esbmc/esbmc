# The frontend renames both defs; `__name__` is the name they are written under.
def f():
    return 1


assert f.__name__ == "f"
from lib import *

assert f() == 2


def abs(x):
    return x


assert abs.__name__ == "abs"

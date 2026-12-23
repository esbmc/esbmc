# The import binds `f` last, so a read after it calls lib's `f`.
def f():
    return 1


assert f() == 1
from lib import f

assert f() == 2

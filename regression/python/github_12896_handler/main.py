# The import succeeds, so the def in the handler never runs.
try:
    from lib import f
except ImportError:

    def f():
        return 1


try:
    from no_such_module_12896 import k
except ImportError:

    def k():
        return 3


try:
    from math import floor
except ImportError:

    def floor(x):
        return int(x)


assert f() == 2
assert k() == 3
assert floor(5) == 5

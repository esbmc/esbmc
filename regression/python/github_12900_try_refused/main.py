# An import inside a try may leave the builtin bound (#12900).
try:
    from lib import abs
except ImportError:
    pass

assert abs(-3) == 7

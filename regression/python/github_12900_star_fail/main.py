# A star import that shadows builtins binds only what __all__ lists (#12900).
from lib import *

assert abs(-3) == 7
assert max(1, 2) == 0

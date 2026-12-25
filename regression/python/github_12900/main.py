# An import that shadows a builtin is what a call by its name runs (#12900).
from lib import abs

assert abs(-3) == 7

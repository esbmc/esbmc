# #13729: a private name in an Enum stays out of its members once mangled.
from enum import Enum


class Color(Enum):
    RED = 1
    GREEN = 2
    __hidden = 3


n = 0
for c in Color:
    n += 1
assert n == 2

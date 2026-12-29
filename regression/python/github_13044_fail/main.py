from enum import Enum


class E(Enum):
    A = 1
    C = 2


n = 0
for m in E:
    n += 1
assert n == 1

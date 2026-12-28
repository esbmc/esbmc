from enum import Enum


class E(Enum):
    A = 1
    B = 1
    C = 2


n = 0
total = 0
for m in E:
    n += 1
    total += m.value
assert n == 2
assert total == 3

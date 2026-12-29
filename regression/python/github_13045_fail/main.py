from enum import Enum


class E(Enum):
    A = 1
    B = 1
    C = 2


assert E.A != E.B

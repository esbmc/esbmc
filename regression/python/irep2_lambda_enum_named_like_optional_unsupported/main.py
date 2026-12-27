# A lambda's Enum result is refused whatever the class is called. int() of it
# is a TypeError, which was missed when the name contained "Optional_".
from enum import Enum


class Optional_kind(Enum):
    A = 1


pick = lambda: Optional_kind.A
n = int(pick())

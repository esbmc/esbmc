# A variable, a module, a name of a star import and one that a def rebinds.
from one import N, h, only_one

n = N
from two import N

assert (n, N, only_one()) == (1, 2, 10)

h1 = h()


def h():
    return 3


assert (h1, h()) == (1, 3)

import one as m

m1 = m.f()
import two as m

assert (m1, m.f()) == (1, 2)

from one import *

f1 = f()
from two import f

assert (f1, f(), k()) == (1, 2, 4)

# The same object bound twice is no rebinding, so `p` may run in between.
from one import k


def p():
    return k()


assert p() == 4
from one import k

assert p() == 4

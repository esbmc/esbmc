from m import func as h

import random

flag = random.random() < 0.5
try:
    r = h(flag)()
    assert flag and r == 1
except TypeError:
    assert not flag

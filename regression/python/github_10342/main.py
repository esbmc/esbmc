# #10342: a call of a function returned by another module's def may return str or int.
import random
from helper import pick

flag = random.random() < 0.5
r = pick(flag)()
if flag:
    assert r == "a"
else:
    assert r == 1

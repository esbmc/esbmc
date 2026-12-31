# #10342: the str returned through another module's def is checked as a str.
import random
from helper import pick

flag = random.random() < 0.5
r = pick(flag)()
if flag:
    assert r == "b"
else:
    assert r == 1

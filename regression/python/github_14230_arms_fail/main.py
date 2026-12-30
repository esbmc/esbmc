import random

flag = random.random() < 0.5
if flag:
    ls = [[1], 5]
else:
    ls = [[2]]
if flag:
    assert ls[1] != 5

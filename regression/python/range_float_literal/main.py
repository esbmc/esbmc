try:
    for i in range(2.5):
        pass
    assert False
except TypeError:
    pass

n = 0
try:
    for i in range(0, 4, 2.0):
        n += 1
except TypeError:
    n = -1
assert n == -1

for i in range(3):
    n += 1
assert n == 2

r = reversed([1, 2])
g = (x for x in [1, 2])

raised = 0
try:
    len(r)
except TypeError:
    raised += 1
try:
    len(g)
except TypeError:
    raised += 1
try:
    len(x * 2 for x in [1])
except TypeError:
    raised += 1

assert raised == 3
assert list(reversed([1, 2])) == [2, 1]
assert len([x for x in [1, 2]]) == 2

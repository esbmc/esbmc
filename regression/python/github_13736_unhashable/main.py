d = {1: 2, (1, 2): 3}
s = {1, 2}
key = [3]
raised = 0

try:
    h = hash([1])
except TypeError:
    raised += 1
try:
    e = {(1, [2]): 3}
except TypeError:
    raised += 1
try:
    t = {(1, 2), {3: 4}}
except TypeError:
    raised += 1
try:
    s.add(key)
except TypeError:
    raised += 1
try:
    d[key] = 3
except TypeError:
    raised += 1
try:
    b = [1] in d
except TypeError:
    raised += 1

assert raised == 6
assert d[(1, 2)] == 3
assert len(s) == 2
f = frozenset([1])
g = {f: 5}
assert len(g) == 1

from collections import deque

d = deque([(1, 2)])
d.appendleft(5)
assert d[1] == (2, 2)

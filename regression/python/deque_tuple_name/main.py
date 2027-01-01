from collections import deque

t = (1, 2)
d = deque(t)
assert d[0] == 1 and len(d) == 2

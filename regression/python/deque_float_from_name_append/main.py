from collections import deque

l = [1.5]
d = deque(l)
d.append(2.5)
assert d[0] + d[1] == 4.0

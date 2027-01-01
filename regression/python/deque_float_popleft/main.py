from collections import deque

d = deque([1.5, 2.5])
x = d.popleft()
assert x == 1.5 and len(d) == 1

from collections import deque

c = nondet_bool()
q = deque([5, 6])
if c:
    q = deque()
else:
    x = q.popleft()
    assert x != 5

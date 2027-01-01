from collections import deque

d = deque(['x'])
for s in d:
    assert s == 'x'

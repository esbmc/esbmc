from collections import deque


def push(d, v):
    d.append(v)


q = deque()
push(q, 3)
x = q.popleft()
assert x != 3

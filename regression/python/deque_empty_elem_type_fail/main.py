from collections import deque


def push(d, v):
    d.append(v)


q = deque()
push(q, 3)
push(q, 4)
x = q.popleft()
y = q.popleft()
assert y != 4

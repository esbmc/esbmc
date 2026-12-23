from collections import deque


class Node:
    def __init__(self, v: int) -> None:
        self.v: int = v


a = Node(1)

q = deque()
q.append(a)
q = deque()
q.append("ab")
q.append(1)
assert q.popleft() == "ab"
assert q.popleft() == 1

f = deque()
f.append(1.5)
assert f[0] == 1.5

p = deque()
p.append((a, 2))
node, dist = p.popleft()
assert node is a
assert dist == 2

s = deque()
s.append(Node(3))
assert s.popleft().v == 3
x = Node(4)
s.append(Node(5))
x = s.popleft()
assert x.v == 5

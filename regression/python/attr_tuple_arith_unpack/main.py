class Node:
    def __init__(self, a):
        self.pos = (a, a + 1)

n = Node(1)
x, y = n.pos
assert x + y == 3

class Node:
    def __init__(self, v: int) -> None:
        self.v: int = v


xs = []
xs.append(Node(3))
xs.insert(0, Node(2))
assert xs[1].v == 3
x = xs.pop(0)
assert x.v == 2
y = xs.pop()
assert y.v != 3

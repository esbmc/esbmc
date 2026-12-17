class Node:
    def __init__(self, pos: tuple[int, int]):
        self.pos = pos


n = Node((5, 6))
x, y = n.pos
assert x == 5 and y == 6

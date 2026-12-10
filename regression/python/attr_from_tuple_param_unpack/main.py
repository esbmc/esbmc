class Node:
    def __init__(self, pos):
        self.pos = pos


nodes = [Node((1, 2)), Node((3, 4))]
s = 0
for node in nodes:
    (x, y) = node.pos
    s += x + y
assert s == 10

class Node:
    def __init__(self, pos):
        self.pos = pos


n = Node((1, 2))
assert n.pos[0] == 1
assert n.pos[1] == 2

class Node:
    def __init__(self):
        self.items = None


def total(n: Node) -> int:
    xs: list[int] = n.items
    return xs[0] + len(xs)


node = Node()
node.items = [1, 2]
assert total(node) == 4

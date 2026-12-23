# A walrus stored in a list item binds its target once (#12909).
def store() -> int:
    n = 0
    items = [0, 0]
    items[1] = (n := n + 1)
    return n


assert store() == 2

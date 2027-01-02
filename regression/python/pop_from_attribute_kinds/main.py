class Item:

    def __init__(self, n: int) -> None:
        self.n: int = n


class Walk:

    def __init__(self) -> None:
        self.todo: list[tuple[int, int]] = []
        self.costs: list[float] = []
        self.items: list[Item] = []
        self.seen = []

    def step(self) -> int:
        row, column = self.todo.pop()
        return row + column


w = Walk()
w.todo.append((1, 2))
assert w.step() == 3

w.costs.append(1)
w.costs.append(0.5)
assert w.costs.pop() == 0.5
assert w.costs.pop() == 1

w.items.append(Item(4))
item = w.items.pop()
assert item.n == 4

w.seen.append(2.5)
w.seen.append(3.5)
assert w.seen[0] == 2.5
assert w.seen.pop() == 3.5

class Stack:

    def __init__(self) -> None:
        self.items = []

    def push(self, item: float) -> None:
        self.items.append(item)

    def pop(self) -> float:
        return self.items.pop()


class Walk:

    def __init__(self) -> None:
        self.todo = []

    def push(self, row: int, column: int) -> None:
        self.todo.append((row, column))

    def step(self) -> int:
        position = self.todo.pop()
        return position[0] + position[1]


s = Stack()
s.push(1.5)
s.push(2.5)
assert s.items[0] == 1.5
assert s.pop() == 2.5

w = Walk()
w.push(1, 2)
assert w.step() == 3

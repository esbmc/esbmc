class Stack:

    def __init__(self) -> None:
        self.items: list[str] = []

    def push(self, item: str) -> None:
        self.items.append(item)

    def pop(self) -> str:
        return self.items.pop()


class Box:

    def __init__(self) -> None:
        self.values = [1.5, 2.5]


s = Stack()
s.push("a")
s.push("b")
assert s.pop() == "b"
assert s.pop() == "a"

b = Box()
assert b.values.pop() == 2.5
assert b.values.pop(0) == 1.5

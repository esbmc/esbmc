class Stack:

    def __init__(self) -> None:
        self.items: list[list[int]] = []

    def top(self) -> int:
        return self.items.pop()[0]


rows = [[1, 2], [3, 4], [5, 6]]
assert rows.pop()[-1] == 6 and len(rows) == 2
assert len(rows) == 2 and rows.pop()[0:1] == [3]
assert rows.pop(0)[1] == 2 and len(rows) == 0

words = ["ab", "cd"]
assert words.pop()[0] == "c" and len(words) == 1

halves: list[list[float]] = [[1.5], [2.5]]
row = halves.pop()
assert row[0] == 2.5

s = Stack()
s.items.append([1])
s.items.append([4])
assert s.top() == 4 and len(s.items) == 1

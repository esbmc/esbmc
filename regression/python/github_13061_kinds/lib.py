count = 1
ratio = 1.5
name = "ab"
pair = (1, 2)
items = [1, 2]
table = {"a": 1}
seen = {1}
nothing = None


class Counter:

    def step(self) -> None:
        global count
        count += 1


class Box:

    def __init__(self, v: int) -> None:
        self.v = v


box = Box(1)


def grow() -> None:
    items.append(3)
    table["a"] = 7
    box.v = 7


def bump() -> None:
    global ratio, name, pair, items, table, seen, nothing, box
    Counter().step()
    ratio = 2.5
    name = "cd"
    pair = (3, 4)
    items = [9]
    table = {"a": 0}
    seen = {2, 3}
    nothing = 5
    box = Box(2)

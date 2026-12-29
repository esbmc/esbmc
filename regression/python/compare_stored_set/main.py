from typing import Optional


class Box:

    def __init__(self) -> None:
        self.items: set = {1, 2}


def same(s: Optional[set]) -> bool:
    return s == {2, 1}


box = Box()
assert box.items == {2, 1}
rows = [{1, 2}, {3}]
assert rows[0] == {2, 1} and rows[1] != {1, 2}
table = {"a": {1, 2}}
assert table["a"] == {1, 2}
pair = ({1, 2}, 3)
assert pair[0] == {1, 2}
assert same({1, 2}) and not same({1})
assert rows[1] <= {3, 4} and not rows[0] < {1, 2}

fresh = {4, 5}
box.items = fresh.copy()
assert box.items == {5, 4}
again = box.items.copy()
assert again == {4, 5}

assert [1, 2] != {1, 2} and [1, 2].copy() != {1, 2}

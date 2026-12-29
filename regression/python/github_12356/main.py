class O:

    def __init__(self, v: int):
        self.v = v


d: dict[str, O] = {}
x = d.get("P")
assert x is None

e: dict[str, O] = {"Q": O(3)}
y = e.get("Q")
assert y is not None
assert e.get("R") is None

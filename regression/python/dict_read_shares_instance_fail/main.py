class P:

    def __init__(self, x: float):
        self.x = x


d = {"a": P(1.0)}
v = d["a"]
v.x = 5.0
assert d["a"].x == 1.0

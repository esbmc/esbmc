c = 0


def t() -> int:
    global c
    c += 1
    return c


a = b = t()
assert c == 1
assert a == 1 and b == 1

# The value is read before the first target is bound.
a = b = a + 1
assert a == 2 and b == 2

# Every target names the one object.
xs = ys = [1]
xs.append(2)
assert len(ys) == 2


class Pair:

    def __init__(self) -> None:
        self.left = self.right = "ab"


assert Pair().right == "ab"


class Names:
    first = second = "a" + "b"


assert Names.second == "ab"


def table() -> dict[str, int]:
    return {"k": 7}


def read() -> int:
    d = e = table()
    return d["k"] + e["k"]


assert read() == 14

# A dict display that calls a function is evaluated once too.
m = n = {"k": t()}
assert c == 2 and n["k"] == 2
p = q = {"k": (1, "s")}
assert q["k"][1] == "s"

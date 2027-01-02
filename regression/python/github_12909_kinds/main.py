# A walrus inside an assigned value binds its target once, whatever is
# assigned and wherever the value is stored (#12909).
calls = 0


def tick() -> int:
    global calls
    calls += 1
    return calls


def annotated() -> int:
    n = 0
    x: int = (n := n + 1)
    return n * 10 + x


class Box:

    def __init__(self, n: int) -> None:
        self.v = (n := n + 1)
        self.n = n


a = (b := tick())
assert calls == 1 and a == 1 and b == 1

c = 0
d = (e := (c := c + 1) + 1)
assert c == 1 and d == 2 and e == 2

s = "a"
t = (s := s + "b")
assert s == "ab" and t == "ab"

items = [1, 2, 3]
last = (popped := items.pop())
assert len(items) == 2 and last == 3 and popped == 3

n = 0
items[1] = (n := n + 1)
assert n == 1 and items[1] == 1
items[0] = (nothing := None)
assert nothing is None

m = 0
for i in range(2):
    k = -(m := m + 1)
assert m == 2 and k == -2

assert annotated() == 11
box = Box(3)
assert box.v == 4 and box.n == 4

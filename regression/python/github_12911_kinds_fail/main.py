# Each element is read once, in source order, before a later one runs (#12911).
class Box:

    def __init__(self, v: int) -> None:
        self.v = v


n = 0


def bump() -> int:
    global n
    n = n + 1
    return n


def names() -> list[int]:
    k = 1
    return [k, k + 1, (k := 5), k]


def twice() -> list[int]:
    return [(k := 1), (k := 2)]


def floats() -> list[float]:
    k = 1
    return [k, 0.5, (k := 2)]


def lists() -> int:
    a = [1, 2]
    b = [a, (a := [7])]
    return len(b[0]) * 100 + b[0][1] * 10 + b[1][0]


def retyped() -> float:
    a = [1.5, 2.5]
    b = [a, (a := [7])]
    return b[0][1]


def strings() -> str:
    s = "ab"
    ws = [s, (s := "xyz")]
    return ws[0]


assert names() == [1, 2, 5, 5]
assert twice() == [1, 2]
assert floats() == [1.0, 0.5, 2.0]
assert lists() == 227
assert retyped() == 2.5
assert strings() == "ab"
assert [n, bump(), (m := 7)] == [0, 1, 7]
assert [n, len([bump()]), n] == [1, 1, 2]
assert [bump(), len([bump()]), n] == [3, 1, 4]
assert [bump(), (n := 7), n] == [5, 7, 7]

p = Box(1)
q = Box(2)
r = p
boxes = [p, (p := q)]
r.v = 9
assert boxes[0].v == 2

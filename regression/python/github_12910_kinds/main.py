# Each argument is read before a later argument's walrus binds it (#12910).
class Point:

    def __init__(self, x: int, y: int) -> None:
        self.x = x
        self.y = y

    def plus(self, a: int, b: int) -> int:
        return self.x + a * 10 + b


def add(a: int, b: int) -> int:
    return a * 10 + b


def one() -> int:
    return 1


def pick(a: str, b: str) -> str:
    return a


def first(a: list[int], b: list[int]) -> int:
    return a[0] * 10 + b[0]


def grow(a: list[int], b: list[int]) -> None:
    a.append(9)


def add_x(a: Point, b: Point) -> int:
    return a.x * 10 + b.x


def local() -> int:
    k = 1
    return add(k, (k := 5))


def compound() -> int:
    k = 1
    return add(k + 1, (k := 5) + 1)


def keyword() -> int:
    k = 1
    return add(b=k, a=(k := 5))


def twice() -> int:
    return add((k := 1), (k := 2))


def from_call() -> int:
    k = 3
    return add(k, (k := one()))


def through_value() -> int:
    k = 1
    g = add
    return g(k, (k := 5))


def strings() -> str:
    s = "ab"
    return pick(s, (s := "yz"))


def lists() -> int:
    xs = [1]
    return first(xs, (xs := [2]))


def aliased() -> int:
    xs = [1]
    ys = xs
    grow(xs, (xs := [2]))
    return len(ys) * 10 + len(xs)


def instances() -> int:
    p = Point(1, 0)
    q = Point(2, 0)
    return add_x(p, (p := q))


assert local() == 15
assert compound() == 26
assert keyword() == 51
assert twice() == 12
assert from_call() == 31
assert through_value() == 15
assert strings() == "ab"
assert lists() == 12
assert aliased() == 21
assert instances() == 12
in_lambda = lambda k: add(k, (k := 5))
assert in_lambda(1) == 15
n = 1
p = Point(n, (n := 5))
assert p.x == 1 and p.y == 5
assert p.plus(n, (n := 7)) == 58

# The left operand is read, whatever its type, before a walrus on the right
# binds the name it reads (#12982).
class Box:

    def __init__(self, v: int) -> None:
        self.v = v

    def __add__(self, other: "Box") -> int:
        self.v = self.v + 7
        return self.v * 10 + other.v


n = 1


def get() -> int:
    return n


def nested() -> int:
    k = 1
    return (k + 1 + (k := 5)) * 10 + (k := 7) + k


def attribute() -> int:
    p = Box(1)
    k = 3
    return p.v * 100 + k * 10 + (k := 5)


def floats() -> float:
    r = 1.5
    return r * (r := 4.0)


def strings() -> str:
    s = "ab"
    return s + (s := "xyz")


def tuples() -> tuple[int, int, int, int]:
    t = (1, 2)
    return t + (t := (3, 4))


def lists() -> bool:
    xs = [1.5]
    alias = xs
    ys = xs + (xs := [2])
    alias.append(3.5)
    return ys[0] == 1.5 and ys[1] == 2 and len(ys) == 2


def compared() -> bool:
    k = 1
    return k < (k := 5)


def member() -> bool:
    k = 1
    return k in [(k := 5), 7]


def loop() -> int:
    k = 0
    c = 0
    while k < (k := k + 1) and c < 3:
        c = c + 1
    return c


assert nested() == 84
assert attribute() == 135
assert floats() == 6.0
assert strings() == "abxyz"
assert tuples() == (1, 2, 3, 4)
assert lists()
assert compared()
assert not member()
assert loop() == 3
assert get() * 10 + (n := 5) == 15
n += (n := 2)
assert n == 7

w = 1
assert w + (w := 2.5) == 3.5

p = Box(1)
q = Box(2)
r = p
assert p + (p := q) == 82
assert r.v == 8

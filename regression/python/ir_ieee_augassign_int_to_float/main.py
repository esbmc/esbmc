# An augmented assignment binds an int name to its float result, as the plain
# assignment does. Reads before it still see the int.
x = 7
before = x // 2
x /= 2
assert before == 3
assert x == 3.5

half = 1
half -= 0.5
half *= 0.5
assert half == 0.25


def average(values: list[float]) -> float:
    total = 0
    for v in values:
        total += v
    total /= 2
    return total


assert average([0.5, 1.5]) == 1.0


class Scale:

    def mean(self, extra: int) -> float:
        total = 1
        total += extra
        total /= 2
        return total


assert Scale().mean(2) == 1.5


def unannotated(n: int):
    n = 6
    n /= 4
    n *= 2
    return n


assert unannotated(1) == 3

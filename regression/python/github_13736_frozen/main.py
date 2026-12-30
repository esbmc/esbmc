from dataclasses import FrozenInstanceError, dataclass


@dataclass(frozen=True)
class Point:
    x: int

    def move(self) -> None:
        self.x = self.x + 1


class Counter:

    def __init__(self) -> None:
        self.x = 1


calls = 0


def value() -> int:
    global calls
    calls = calls + 1
    return 7


point = Point(1)
errors = 0
try:
    point.x = value()
except FrozenInstanceError:
    errors = errors + 1
try:
    point.x += 1
except AttributeError:
    errors = errors + 1
try:
    point.move()
except FrozenInstanceError:
    errors = errors + 1
assert errors == 3 and calls == 1 and point.x == 1

counter = Counter()
counter.x = 5
assert counter.x == 5

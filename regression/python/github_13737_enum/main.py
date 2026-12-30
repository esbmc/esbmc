from enum import Enum


class Color(Enum):
    RED = 1
    CRIMSON = 1
    BLUE = 2


assert len(Color) == 2
colors = list(Color)
assert len(colors) == 2
assert colors[1] == Color.BLUE
assert tuple(Color)[0] == Color.RED

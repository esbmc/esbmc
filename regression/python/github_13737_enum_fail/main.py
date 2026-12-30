from enum import Enum


class Color(Enum):
    RED = 1
    BLUE = 2


assert len(Color) != 2

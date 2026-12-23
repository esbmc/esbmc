from typing import Any


class Box:
    def __init__(self, value: Any):
        self.value = value


def look_up(key: Any) -> int:
    d = {1: 2}
    return d[key]


assert look_up(Box(1).value) == 2

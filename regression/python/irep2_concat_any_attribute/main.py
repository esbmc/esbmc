from typing import Any


class Box:
    def __init__(self, value: Any):
        self.value = value


box = Box([2, 3])
assert len([1] + box.value) == 3

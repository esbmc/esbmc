from typing import Any


class Box:
    def __init__(self, value: Any):
        self.value = value


box = Box("ab")
if nondet_bool():
    box.value = "cd"
assert box.value == "ab" or box.value == "cd"

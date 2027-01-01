from dataclasses import dataclass


@dataclass
class Point:
    label: str


name = "abc"
other = "xyz"
point = Point(name)
name = other
assert point.label == "xyz"

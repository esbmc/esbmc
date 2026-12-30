from dataclasses import dataclass


@dataclass(eq=False)
class Point:
    x: int


assert Point(1) == Point(1)

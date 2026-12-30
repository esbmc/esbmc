from dataclasses import dataclass


@dataclass(eq=False)
class Point:
    x: int


class Other:
    pass


class Equal:

    def __eq__(self, other: object) -> bool:
        return True


assert Point(1) != Point(1)
assert not Point(1) == Point(1)
assert Point(1) is not Point(1)
assert Other() != Point(1)
assert Equal() == Equal()

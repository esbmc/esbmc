ORIGIN = (0, 9)


def corner(n: int) -> tuple[int, int]:
    return (n, n + 1)


class Box:

    def __init__(self, big: bool, n: int, options: dict[str, tuple[int, int]]):
        self.size = (4, 5) if big else (2, 3)
        self.end = corner(n)
        self.start = ORIGIN
        self.margin = options.get("margin", (1, 1))
        self.point = (n, 1) + (7, )
        self.scores = (0, ) * 3


class Copy:

    def __init__(self, box: Box, path: list[tuple[int, int]]):
        self.size = box.size
        self.first = path[0]


box = Box(True, 6, {"margin": (8, 2)})
copy = Copy(box, [(3, 4)])
assert box.end[1] == 7 and box.start[1] == 9
assert box.margin[0] == 8 and box.point[2] == 7
assert box.scores[2] == 0
assert copy.first[1] == 4
assert copy.size[1] == 3

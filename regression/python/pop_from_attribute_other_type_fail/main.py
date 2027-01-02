class Box:

    def __init__(self) -> None:
        self.values: list[float] = [1.5]


b = Box()
b.values.append("x")
b.values.pop()

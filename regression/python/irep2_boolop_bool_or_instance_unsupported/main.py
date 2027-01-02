class C:

    def __init__(self) -> None:
        self.x: int = 1


c = C()
b: bool = False
r = b or c
assert r

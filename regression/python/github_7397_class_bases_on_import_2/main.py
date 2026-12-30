# A second class makes the pass over skipped base __init__ calls run.
from m import X


class X(X):
    pass


class Y(X):
    def __init__(self) -> None:
        self.w: int = 2


assert Y().w == 2

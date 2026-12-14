import numpy as np


class M:
    def __init__(self) -> None:
        self.w = None

    def get(self, i: int) -> float:
        return self.w[0][i]


m = M()
m.w = np.array([[1.0, 2.0]])
assert m.get(1) == 1.0

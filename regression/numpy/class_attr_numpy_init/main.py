import numpy as np


class M:
    def __init__(self) -> None:
        self.w = np.array([[1.0, 2.0]])

    def get(self, i: int) -> float:
        return self.w[0][i]


m = M()
assert m.get(1) == 2.0

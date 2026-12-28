import numpy as np


def first(a: np.ndarray) -> int:
    return a[0]


x = np.array([1, 2, 3])
assert first(x) == 1
z = [1, 2, 3]
assert first(z) == 1

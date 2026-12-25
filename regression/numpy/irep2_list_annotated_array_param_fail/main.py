import numpy as np


def second(a: list):
    return a[1]


assert second(np.array([3, 4, 5])) == 5

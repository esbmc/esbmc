import numpy as np


def f(a, b):
    return a / b


# NumPy converts each int64 to float64 first; 2596871869076782021 /
# 712411758400910397 of two Python ints is 3.6451838960459577.
v = np.array([2596871869076782021, 712411758400910397])
assert f(v[0], v[1]) != 3.645183896045958

import numpy as np

x = nondet_float()
if x >= 1.0 and x <= 2.0:
    a = np.array([[x, 0.0], [0.0, 3.0]])
    largest = np.linalg.norm(a, 2)
    assert largest < 2.99

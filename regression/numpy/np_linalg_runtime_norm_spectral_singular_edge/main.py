import numpy as np

x = nondet_float()
if x >= 1.0 and x <= 2.0:
    a = np.array([[x, 2.0 * x], [1.0, 2.0]])
    smallest = np.linalg.norm(a, -2)
    assert smallest >= 0.0 and smallest < 1e-9

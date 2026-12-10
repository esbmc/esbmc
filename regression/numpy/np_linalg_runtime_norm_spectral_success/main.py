import numpy as np

x = nondet_float()
if x >= 1.0 and x <= 2.0:
    a = np.array([[x, 0.0], [0.0, 3.0]])
    smallest = np.linalg.norm(a, -2)
    total = np.linalg.norm(a, "nuc")
    assert smallest > 0.99 and smallest < 2.01
    assert total > 3.99 and total < 5.01

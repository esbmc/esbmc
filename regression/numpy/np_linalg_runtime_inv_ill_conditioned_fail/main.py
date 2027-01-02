import numpy as np

x = nondet_float()
if x >= 1e-14 and x <= 1e-13:
    a = np.array([[1.0, 1.0], [1.0, 1.0 + x]])
    try:
        b = np.linalg.inv(a)
        assert abs(b[1][1]) < 1e10
    except np.linalg.LinAlgError:
        pass

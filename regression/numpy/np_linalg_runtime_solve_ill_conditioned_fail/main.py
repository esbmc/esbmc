import numpy as np

x = nondet_float()
if x >= 1e-14 and x <= 1e-13:
    a = np.array([[1.0, 1.0], [1.0, 1.0 + x]])
    try:
        s = np.linalg.solve(a, np.array([1.0, 2.0]))
        assert abs(s[1]) < 1e10
    except np.linalg.LinAlgError:
        pass

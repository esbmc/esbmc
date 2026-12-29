import numpy as np

x = nondet_float()
if x >= 1e-14 and x <= 1e-13:
    a = np.array([[1.0, 1.0], [1.0, 1.0 + x]])
    try:
        s = np.linalg.solve(a, np.array([1.0, 2.0]))
        if abs(s[0]) < 1e300 and abs(s[1]) < 1e300:
            assert abs(s[0] + s[1] - 1.0) <= 1e-9 * (abs(s[0]) + abs(s[1]) + 1.0)
    except np.linalg.LinAlgError:
        pass

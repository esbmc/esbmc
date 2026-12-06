import numpy as np

x = nondet_float()
if x >= 1e-14 and x <= 1e-13:
    a = np.array([[1.0, 1.0], [1.0, 1.0 + x]])
    try:
        b = np.linalg.inv(a)
        if abs(b[0][0]) < 1e300 and abs(b[1][0]) < 1e300:
            assert abs(b[0][0] + b[1][0] - 1.0) <= 1e-9 * (abs(b[0][0]) + abs(b[1][0]) + 1.0)
    except np.linalg.LinAlgError:
        pass

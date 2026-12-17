import numpy as np

x = nondet_float()
y = nondet_float()
if x >= -4.0 and x <= 4.0 and y >= -4.0 and y <= 4.0:
    a = np.array([[3.0, 0.0], [0.0, 4.0]])
    b = np.array([[x, x + 1.0], [y, y + 1.0]])
    z = np.linalg.solve(a, b)
    assert abs(3.0 * z[0][0] - x) < 1e-9
    assert abs(4.0 * z[1][1] - (y + 1.0)) < 1e-9

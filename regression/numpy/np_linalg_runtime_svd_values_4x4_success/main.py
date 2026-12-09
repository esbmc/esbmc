import numpy as np

x = nondet_float()
if x >= 1.0 and x <= 2.0:
    a = np.array([[x, 1.0, 0.0, 0.0],
                  [0.0, 2.0, 1.0, 0.0],
                  [0.0, 0.0, 4.0, 1.0],
                  [0.0, 0.0, 0.0, 6.0]])
    s = np.linalg.svd(a, compute_uv=False)
    energy = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + s[3] * s[3])
    assert abs(energy - (x * x + 59.0)) < 1e-4

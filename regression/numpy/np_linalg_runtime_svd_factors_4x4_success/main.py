import numpy as np

x = nondet_float()
if x >= 1.0 and x <= 2.0:
    a = np.array([[x, 1.0, 0.0, 0.0],
                  [0.0, 2.0, 1.0, 0.0],
                  [0.0, 0.0, 4.0, 1.0],
                  [0.0, 0.0, 0.0, 6.0]])
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    assert u.shape == (4, 4) and s.shape == (4,) and vh.shape == (4, 4)
    reconstructed = (u[0][0] * s[0] * vh[0][0] +
                     u[0][1] * s[1] * vh[1][0] +
                     u[0][2] * s[2] * vh[2][0] +
                     u[0][3] * s[3] * vh[3][0])
    assert abs(reconstructed - x) < 1e-4

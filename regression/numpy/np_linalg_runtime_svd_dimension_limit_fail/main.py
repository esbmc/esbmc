import numpy as np

x = nondet_float()
u, s, vh = np.linalg.svd(np.array([[x, 1.0, 0.0, 0.0], [0.0, 2.0, 1.0, 0.0],
                                   [0.0, 0.0, 4.0, 1.0], [0.0, 0.0, 0.0, 6.0]]))

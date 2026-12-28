import numpy as np

a = np.array([2.0, 4.0])
n = np.array([-1.0, 1.0])
c = np.zeros(2)
np.power(a, n, out=c)
assert c[0] > 1.0

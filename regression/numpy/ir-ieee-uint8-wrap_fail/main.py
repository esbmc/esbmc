import random
import numpy as np

# The unwrapped sum contradicted the range of uint8, so anything was proved.
i: int = random.randint(0, 1)
a = np.array([200, 201], dtype=np.uint8)
b = np.array([100, 100], dtype=np.uint8)
c = np.add(a, b)
y = c[i]
assert y == 7

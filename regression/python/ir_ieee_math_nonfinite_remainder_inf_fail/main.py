# math.remainder of an infinite dividend raises ValueError.
import math

x: float = 1e200
math.remainder(x * x, 3.0)

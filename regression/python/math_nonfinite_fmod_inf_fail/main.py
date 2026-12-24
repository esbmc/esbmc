# math.fmod of an infinite dividend raises ValueError.
import math

x: float = 1e200
math.fmod(x * x, 3.0)

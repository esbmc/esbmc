# math.fsum of opposite infinities raises ValueError.
import math

values: list[float] = [float("inf"), float("-inf")]
math.fsum(values)

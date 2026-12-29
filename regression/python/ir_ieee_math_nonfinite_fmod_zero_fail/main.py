# math.fmod by zero raises ValueError.
import math
from random import randint

y: float = float(randint(0, 0))
math.fmod(1.0, y)

# A function above the import reads what the import binds (#12900).
def g(v: int) -> int:
    return abs(v)


from lib import abs
from math import *

assert g(-3) == 3

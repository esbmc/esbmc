# A star import rebinds the name for what follows it only (#12900).
from lib import pow

x = pow(2, 3)
from math import *

assert x == 77

# A variadic def, a key and a repeated import keep their meaning (#12900).
from lib import sum, largest, local
from lib import pow as pow
from lib import pow
from other import *

assert sum(1, 2, 3) == 16
assert largest() == 1
assert pow(2, 3) == 77
assert local() == 8
assert foo() == 4

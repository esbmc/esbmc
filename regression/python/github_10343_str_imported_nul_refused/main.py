import random
from lib import with_nul

is_int = random.random() < 0.5
if is_int:
    x = 1
else:
    x = "a"
y = with_nul()
assert not (x == y)

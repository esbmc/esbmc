# CPython finds the element: the assertion fails.
import random

a = random.randint(2**70, 2**71)
b = a + 0

joined = [1] + [a]
assert b not in joined

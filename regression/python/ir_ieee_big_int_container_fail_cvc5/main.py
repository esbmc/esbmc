# CPython finds the literal: the assertion fails.
import random

a = random.randint(2**64, 2**64)

assert a not in [1, 18446744073709551616]

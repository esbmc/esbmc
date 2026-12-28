# CPython reads the literal back: the assertion fails.
import random

a = random.randint(2**64, 2**64)

d = {"k": 18446744073709551616}
assert d["k"] != a

import random

x = None if random.random() < 0.5 else "a"
if x is None:
    assert x == "a"

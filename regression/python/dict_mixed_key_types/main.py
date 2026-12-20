import random

d = {"a": 10, 1: 20}
key = "a" if random.random() < 0.5 else 1
r = d[key]
assert r == 10 or r == 20

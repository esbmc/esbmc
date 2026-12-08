import random

d = {"a": 10, 1: 20}
key = "b" if random.random() < 0.5 else 1
r = d[key]

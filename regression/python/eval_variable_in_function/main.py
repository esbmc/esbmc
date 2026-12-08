import random

x = 5
if random.random() < 0.5:
    code = "x + 1"
else:
    code = "x * 2"


def run():
    r = eval(code)
    return r


r = run()
assert r == 6 or r == 10

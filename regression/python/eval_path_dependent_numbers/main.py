import random

if random.random() < 0.5:
    code = "1 + 2"
else:
    code = "3 * 4"
a = eval(code)
assert a == 3 or a == 12

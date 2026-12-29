import random

c = random.randint(65, 90)
s = "%c" % c
assert ord(s) == c + 1

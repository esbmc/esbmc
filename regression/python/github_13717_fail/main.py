# #13717: randint with an empty range raises an uncaught ValueError.
import random

random.randint(5, 1)
assert False

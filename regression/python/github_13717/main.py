# #13717: randint with an empty range raises a ValueError that can be caught.
import random

caught = False
try:
    random.randint(5, 1)
except ValueError:
    caught = True
assert caught
assert random.randint(3, 3) == 3

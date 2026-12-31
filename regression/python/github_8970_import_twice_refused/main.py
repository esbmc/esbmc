# A name that the program may import twice is not dispatched.
from helper import f, g
if nondet_bool():
    from other import f

h = f if nondet_bool() else g
r = h()

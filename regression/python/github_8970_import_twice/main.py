# The second import binds `f` last, so the call is dispatched over other's `f`.
from helper import f, g
from other import f

h = f if nondet_bool() else g
r = h()
assert r == "b" or r == 1

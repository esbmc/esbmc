class K:
    t = "xy"
    u = t
    v: str = t
    n = len(t)


k = K()
assert K.u == "xy"
assert k.u == "xy"
assert k.v == "xy"
assert k.n == 2

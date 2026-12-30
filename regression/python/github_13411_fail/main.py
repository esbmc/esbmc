s = "ab"


def u() -> None:
    global s
    s = "xy"


r = s
u()
assert r == "xy"

# The functions return different types, and neither returns what is asserted
# (#8355, #8404, #13314).
def f() -> int:
    return 1


def g() -> str:
    return "a"


h = f if nondet_bool() else g
assert h() == 2 or h() == "b"

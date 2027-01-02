def g(c: bool) -> str:
    sep = ", "
    t = "x"
    for _ in ["a"]:
        if c:
            t = ""
        else:
            t = sep
    sep = "xy"
    return t + sep


assert g(False) == ", xy"
assert g(True) == "xy"

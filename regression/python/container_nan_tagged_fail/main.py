# v is a float or a str by branch, so its list compares tagged elements.
def pick(c: bool, n: float):
    if c:
        return n
    return "a"


v = pick(True, float("nan"))
xs = [v]
ys = [v]
assert xs != ys

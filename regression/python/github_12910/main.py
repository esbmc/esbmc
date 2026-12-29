# An argument is read before a later argument's walrus binds it (#12910).
def add(a: int, b: int) -> int:
    return a * 10 + b


k = 1
assert add(k, (k := 5)) == 15
assert k == 5

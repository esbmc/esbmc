def f(n: int) -> str:
    return hex(n + 1)


s = f(255)
assert s == "0x100"

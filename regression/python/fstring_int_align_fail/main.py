def f(x: int) -> str:
    return f"{x:^6}"


assert f(7) == "  7   "
assert f(-7) == "  -7  "
assert f(10) == "  10  "
assert f(10) == "   10 "

def f(v: int) -> str:
    return f"{v:x}|{v:X}|{v:o}|{v:b}"


assert f(255) == "ff|FF|377|11111111"
assert f(-10) == "-a|-A|-12|-1010"
assert f(0) == "0|0|0|0"

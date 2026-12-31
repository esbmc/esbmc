def f(v: int) -> str:
    return f"{v:x}|{v:X}|{v:o}|{v:b}"


assert f(-10) == "-a|-a|-12|-1010"

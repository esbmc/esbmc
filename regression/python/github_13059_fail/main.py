def g(c: bool) -> int:
    if c:
        from lib import f
        return f()
    return 0


assert g(True) == 3

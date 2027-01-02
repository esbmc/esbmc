def g(c: bool) -> str:
    sep = ", "
    for _ in ["a"]:
        if c:
            t = ""
        else:
            t = sep
    return t


assert len(g(True)) == 1

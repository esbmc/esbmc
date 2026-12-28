def first(text: bool) -> str:
    c = (1, )
    if text:
        c = ("a", )
    return str(c[0])


assert first(False) == "1"

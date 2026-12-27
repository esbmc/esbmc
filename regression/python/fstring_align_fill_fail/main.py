def starred(x: int) -> str:
    return f"{x:*>4}"


assert starred(5) == "***5"
assert starred(-5) != "**-5"

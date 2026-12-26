def g(x: int) -> str:
    return "{v}{v}".format(v=x)


assert g(4) == "4"

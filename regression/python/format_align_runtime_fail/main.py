def right(x: int) -> str:
    return "{:>3}".format(x)


assert right(7) == "  7"
assert right(12) != " 12"

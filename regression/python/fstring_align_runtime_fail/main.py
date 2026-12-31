def right(x: int) -> str:
    return f"{x:>3}"


assert right(5) == "  5"
assert right(-5) != " -5"

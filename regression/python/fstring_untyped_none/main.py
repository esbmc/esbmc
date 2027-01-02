def show(x) -> str:
    return f"{x}"


def wrap(x) -> str:
    return f"<{x!s}>"


assert show(None) == "None"
assert wrap(None) == "<None>"
assert show("ab") == "ab"

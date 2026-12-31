def show(o: None) -> str:
    return f"{o!r}"


assert show(None) == "None"

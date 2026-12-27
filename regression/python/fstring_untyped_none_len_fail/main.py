def wrap(x) -> str:
    return f"<{x!s}>"


assert len(wrap(None)) == 2

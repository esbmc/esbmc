def pad(width: int | None = None) -> str:
    return "0" * (width or 1)


assert pad(3) != "000"

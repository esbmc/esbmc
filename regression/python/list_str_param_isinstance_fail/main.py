def is_str(s: str) -> bool:
    return isinstance(list(s), str)


assert is_str('xy')

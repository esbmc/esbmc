import typing


def upper(s: str) -> str:
    return s.upper()


assert typing.get_origin(int) is None
assert upper("é") == "é"

import typing


def upper(s: str) -> str:
    return s.upper()


def lower(s: str) -> str:
    return s.lower()


assert upper("é") == "É"
assert lower("É") == "é"
assert upper("ab") == "AB"
assert typing.get_origin(int) is None
assert typing.get_args(int) == ()

import re


def is_valid(kind: int) -> bool:
    try:
        if kind == 0:
            re.compile("(")
        elif kind == 1:
            re.match("[a", "a")
        else:
            re.compile("(a)")
        return True
    except re.error:
        return False


assert not is_valid(0)
assert not is_valid(1)
assert is_valid(2)

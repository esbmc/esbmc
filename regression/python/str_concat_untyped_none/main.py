def is_string_like(obj) -> bool:
    try:
        obj + ""
    except TypeError:
        return False
    return True


assert is_string_like("a")
assert not is_string_like(None)

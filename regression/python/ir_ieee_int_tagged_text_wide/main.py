def convert(is_text: bool) -> int:
    x = "18446744073709551617" if is_text else 3
    return int(x)


assert convert(True) == 18446744073709551617
assert convert(False) == 3

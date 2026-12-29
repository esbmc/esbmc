# Regression for #10357.
def padded(x: int) -> str:
    return "%04d" % x


def spaced(x: int) -> str:
    return "%5i" % x


def check_type_error(x: int) -> None:
    try:
        "%5.0d %d" % ("a", x)
        assert False
    except TypeError:
        pass


assert padded(-7) == "-007"
assert padded(7) == "0007"
assert padded(0) == "0000"
assert padded(12345) == "12345"
assert spaced(-7) == "   -7"
check_type_error(1)

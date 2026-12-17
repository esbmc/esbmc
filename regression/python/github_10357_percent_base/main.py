
# Regression for #10357.
import random


def hex_pad(x: int) -> str:
    return "%02x" % x


def hex_upper(x: int) -> str:
    return "%X" % x


def octal(x: int) -> str:
    return "%o" % x


def hex_wide(x: int) -> str:
    return "%5x" % x


def hex_signed(x: int) -> str:
    return "%04x" % x


def fstring_hex(x: int) -> str:
    return f"{x:02x}"


assert hex_pad(10) == "0a"
assert hex_pad(255) == "ff"
assert hex_pad(4096) == "1000"
assert hex_upper(255) == "FF"
assert octal(8) == "10"
assert hex_wide(255) == "   ff"
assert hex_signed(-10) == "-00a"
assert fstring_hex(7) == "07"


def symbolic() -> None:
    n = random.randint(171, 171)
    assert "%02x" % n == "ab"
    assert "%06X" % n == "0000AB"
    assert "%5o" % n == "  253"
    assert f"{n:010b}" == "0010101011"


symbolic()

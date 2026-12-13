def f(v: int) -> str:
    return hex(-v) + "|" + oct(+v) + "|" + bin(~v) + "|" + chr(-v)


assert f(-65) == "0x41|-0o101|0b1000000|A"
assert f(-97) == "-0x61|-0o141|0b1100000|a"

def main() -> None:
    i = nondet_int()
    __ESBMC_assume(0 <= i <= 1)
    s = "a.b" if i == 0 else "c.d"
    parts = s.split(".", 1)
    assert len(parts) == 2
    assert parts[0] == "a" or parts[0] == "c"
    assert parts[1] == "b" or parts[1] == "d"


main()

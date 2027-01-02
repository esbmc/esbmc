def main() -> None:
    i = nondet_int()
    __ESBMC_assume(0 <= i <= 1)
    s = "a.b" if i == 0 else "c.d"
    parts = s.split(".", 1)
    assert parts[0] == "a"


main()

b = b"abcd"
n: int = nondet_int()
__ESBMC_assume(n >= 0 and n <= 6)

head = b[:n]
assert len(head) == (n if n < 4 else 4)

tail = b[3:n]
assert len(tail) == (1 if n > 3 else 0)

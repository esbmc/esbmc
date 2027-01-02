b = b"abcd"
n: int = nondet_int()
__ESBMC_assume(n >= 0 and n <= 6)

head = b[:n]
assert len(head) == n

tail = b[3:n]
assert len(tail) == (n - 3 if n < 4 else 1)

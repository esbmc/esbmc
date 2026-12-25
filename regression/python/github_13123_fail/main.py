# github.com/esbmc/esbmc/issues/13123
n = 0


def bump() -> int:
    global n
    n = n + 1
    return n


s = {bump(), bump()}
assert len(s) == 1

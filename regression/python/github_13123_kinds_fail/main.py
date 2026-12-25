# github.com/esbmc/esbmc/issues/13123: None is not equal to the str before it.
def f(k: int) -> str | None:
    if k == 0:
        return None
    return "q"


s = {f(1), f(0)}
assert len(s) == 1

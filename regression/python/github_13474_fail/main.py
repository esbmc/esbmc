# #13474: xs is [None], so the assertion fails.
def f(k: int) -> str | None:
    if k == 0:
        return None
    return "q"


xs = [f(0)]
assert None not in xs

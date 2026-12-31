# #13474: `in` finds a None or str returned as str | None.
def f(k: int) -> str | None:
    if k == 0:
        return None
    return "q"


xs = [f(0)]
assert None in xs
ys = [f(1)]
assert None not in ys
assert "q" in ys
assert None in {f(0)}

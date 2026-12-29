class C:

    def f(self) -> dict[str, dict[str, int]]:
        return {"U": {"t": 1}}


u = C().f()['U']
assert u.get("t") == 2

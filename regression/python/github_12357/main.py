class C:

    def f(self) -> dict[str, dict[str, int]]:
        return {"U": {"t": 1}}

    @staticmethod
    def g() -> dict[str, dict[str, int]]:
        return {"U": {}}


u = C().f()['U']
if not u:
    u = {}
assert u.get("t") == 1

v = C.g()["U"]
assert v.get("t") is None

d = C().f()
w = d["U"]
assert w["t"] == 1

for k, x in C().f().items():
    assert x.get("t") == 1

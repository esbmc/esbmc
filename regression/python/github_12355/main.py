class O:
    pass


d: dict[str, int] = {"k": 1}
if bool(d.get("P")) or d.get("D"):
    assert False
assert not (bool(d.get("P")) or d.get("D"))
assert bool(d.get("k")) or d.get("D")

objs: dict[str, O] = {"P": O()}
x = objs["P"]
assert bool(x)
if not x:
    assert False

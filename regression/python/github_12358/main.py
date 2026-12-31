class O:
    pass


d: dict[str, O] = {"P": O()}
assert bool(d.get("P"))
if not d.get("P"):
    assert False

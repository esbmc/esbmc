class O:
    pass


d: dict[str, O] = {"P": O()}
if d.get("P"):
    assert False

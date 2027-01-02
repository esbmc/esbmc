class O:
    pass


d: dict[str, O] = {"P": O()}
x = d["P"]
if x:
    assert False

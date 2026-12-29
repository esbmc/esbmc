class O:
    pass


d: dict[str, O] = {}
x = d.get("P")
assert x is not None

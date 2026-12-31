# A dict is false once its last key is deleted.
d: dict[str, int] = {"a": 1}
del d["a"]
assert d

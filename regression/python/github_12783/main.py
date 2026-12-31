assert str(b"b", "utf-8") == "b"
data = b"hi"
assert str(data, "ascii") == "hi"
assert str(b"ok", encoding="utf-8") == "ok"

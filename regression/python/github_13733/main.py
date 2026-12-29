# #13733: f-strings, str.format and print run __str__, or else __repr__.
calls = 0


class Item:

    def __str__(self) -> str:
        global calls
        calls += 1
        return "item"


class Point:

    def __repr__(self) -> str:
        return "P"


item = Item()
assert f"<{item}>" == "<item>"
assert "{}".format(item) == "item"
print(item)
assert calls == 3
point = Point()
assert f"{point}" == "P"

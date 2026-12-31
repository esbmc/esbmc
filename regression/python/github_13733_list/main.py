# #13733: the text of a list display runs the __repr__ of each instance in it.
calls = 0


class Item:

    def __repr__(self) -> str:
        global calls
        calls += 1
        return "I"


class Other:

    def __repr__(self) -> str:
        global calls
        calls += 10
        return "O"


item = Item()
text = repr([item, 1, "a", None, Other()])
assert calls == 11
text = str([Item()])
assert calls == 12
text = f"{[item]}"
assert calls == 13
print([item])
assert calls == 14

flag = nondet_bool()
text = repr([item]) if flag else ""
assert calls == (15 if flag else 14)

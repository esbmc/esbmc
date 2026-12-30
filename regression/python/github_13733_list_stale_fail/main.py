# #13733: a list held in a name may be another list by the time it is shown, so
# the __repr__ of Item must not run for an Other.
calls = 0


class Item:

    def __repr__(self) -> str:
        global calls
        calls += 1
        return "I"


class Other:

    def __repr__(self) -> str:
        return "O"


items = [Item()]


def show() -> None:
    text = repr(items)


items = [Other()]
show()
assert calls == 1

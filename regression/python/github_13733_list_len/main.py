# #13733: len() of the text of a list display runs each __init__ and __repr__ once.
created = 0
shown = 0


class Item:

    def __init__(self) -> None:
        global created
        created += 1

    def __repr__(self) -> str:
        global shown
        shown += 1
        return "I"


size = len(repr([Item()]))
assert created == 1
assert shown == 1
size = len("x" + str([Item()]))
assert created == 2
assert shown == 2

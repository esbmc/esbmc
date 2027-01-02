class Entry:
    def __init__(self, name: str, size: int):
        self.key = (name, size)


e = Entry("abc", 3)
name, size = e.key
assert size == 3
assert name != "abc"

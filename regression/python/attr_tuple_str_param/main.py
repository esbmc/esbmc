class Entry:
    def __init__(self, name: str, size: int):
        self.key = (name, size)


e = Entry("abc", 3)
assert e.key[0] == "abc"
name, size = e.key
assert name == "abc" and size == 3

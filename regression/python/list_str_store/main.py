def rename(names: list[str], name: str) -> None:
    names[0] = name


words = ["a", "bc", "c"]
words[1] = "d"
assert words == ["a", "d", "c"]
words[0], words[2] = words[2], "efg"
assert words == ["c", "d", "efg"]
assert "efg" in words
assert words.index("c") == 0

names = ["al", "bob"]
rename(names, "carol")
assert names == ["carol", "bob"]

last = "x"
names[1] = last
last = "y"
assert names == ["carol", "x"]

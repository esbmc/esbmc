names = ["a", "bc", "def"]
kept = []
for name in names:
    kept.append(name)
assert kept == ["a", "bc", "def"]
assert [name + "!" for name in names] == ["a!", "bc!", "def!"]

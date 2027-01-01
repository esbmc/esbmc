word = chr(233) + "a"
assert word.find("a") == 1
assert len(word) == 2
assert word[1] == "a"
assert word[1:] == "a"

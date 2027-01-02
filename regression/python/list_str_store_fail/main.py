words = ["a", "bc", "c"]
words[1] = "d"
assert words[1] == "d"
assert words != ["a", "d", "c"]

padded = "ab".rjust(4, "é")
assert padded.find("a") == 4

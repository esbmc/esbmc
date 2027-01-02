# An indexed character is stored in a list as a one-character str.
s = "abc"
letters = []
letters.append(s[0])
assert len(letters[0]) != 1

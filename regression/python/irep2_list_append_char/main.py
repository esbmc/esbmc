# An indexed character is stored in a list as a one-character str.
s = "abc"
letters = []
letters.append(s[0])
assert letters[0] == "a"

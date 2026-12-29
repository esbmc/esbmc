s = f"{0:c}"
assert len(s) == 1
assert ord(s[0]) == 0
assert s == chr(0)
t = f"{65:c}"
assert t == "A"

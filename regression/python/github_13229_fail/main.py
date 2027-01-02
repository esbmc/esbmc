# #13229: a str concatenated with a walrus and assigned to the same name.
s = "ab"
s = s + (s := "cd")
assert s != "abcd"

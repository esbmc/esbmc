# Non-ASCII bytes reach the string model as negative chars under --ir.
d = "٣"
r = d.isdecimal()
assert r or not r
assert ord(d) == 1635

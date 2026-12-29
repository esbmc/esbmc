s = input()
l = [s]
assert s in l
l.append("B")
assert l.count("B") <= 2

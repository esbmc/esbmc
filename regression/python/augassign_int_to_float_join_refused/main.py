# A double cannot hold 2**53 + 1, the value of x on the path taken here.
double_it = False
x = 2**53 + 1
if double_it:
    x += 0.5
assert x == 9007199254740993

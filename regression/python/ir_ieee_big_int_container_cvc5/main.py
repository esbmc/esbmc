# A literal past 64 bits stored in a container equals the same int computed at
# run time.
import random

a = random.randint(2**64, 2**64)

l = [1, 18446744073709551616]
assert l[1] == a
assert a in l
assert l.count(a) == 1

l.append(-18446744073709551616)
assert -a in l

assert a in {1, 18446744073709551616}

d = {18446744073709551616: 7}
assert d[a] == 7

v = {"k": 18446744073709551616}
assert v["k"] == a

# 2**64 and 2**64 + 1 round to the same float.
assert [1, 18446744073709551616] == [1, a]
assert [1, 18446744073709551617] != [1, a]

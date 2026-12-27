# #13184: a class imported under another name is constructed and called.
from lib import C as D

d = D()
assert d.m() == 1
assert D().m() == 1
assert isinstance(d, D)

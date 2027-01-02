# #13184: a class imported under another name is constructed and called.
from lib import C as D

d = D()
assert d.m() == 2

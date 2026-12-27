# #13182: a call through a module's alias of a def types its parameter.
from lib import f

assert f(2.5) != 1.25

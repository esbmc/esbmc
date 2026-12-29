from m import func

a = func(False)
try:
    a()
except TypeError:
    pass

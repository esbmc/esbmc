def side():
    global flag
    flag = True


flag = False
assert not flag
side()
assert not flag

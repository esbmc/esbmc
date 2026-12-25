def side():
    global flag
    flag = True
    return "x"


flag = False
print(side())
assert flag

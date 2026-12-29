# Regression for #10357.
def padded(x: int) -> str:
    return "%04d" % x


assert padded(-7) == "00-7"

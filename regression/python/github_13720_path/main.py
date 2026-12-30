import os.path


def base(path: str) -> str:
    return os.path.basename(path)


assert os.path.basename("/home/report.txt") == "report.txt"
assert base("report.txt") == "report.txt"
assert base("/home/") == ""
assert base("") == ""

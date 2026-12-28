# #13719: users |= {...} in the callee changes the caller's set.
def add_admin(users: set) -> None:
    users |= {"admin"}


users = {"guest"}
add_admin(users)
assert "admin" not in users

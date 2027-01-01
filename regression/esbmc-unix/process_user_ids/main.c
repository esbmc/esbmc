#include <assert.h>
#include <sys/types.h>
#include <unistd.h>

int main(void)
{
  assert(getuid() == getuid() && getegid() == getegid());
  uid_t user = getuid();
  if (geteuid() == 0)
  {
    // Gives up the privileges for good.
    if (setgid(getgid()) != 0 || setuid(user) != 0)
      return 1;
    assert(getuid() == user && geteuid() == user);
    assert(getegid() == getgid());
  }
  if (seteuid(7) == 0)
    assert(geteuid() == 7 && getuid() == user);
  pid_t session = setsid();
  assert(session == -1 || session == getpid());
  assert(getpgrp() > 0);
  return 0;
}

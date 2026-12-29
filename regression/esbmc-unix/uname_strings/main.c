#include <assert.h>
#include <sys/utsname.h>

int main(void)
{
  struct utsname u;
  if (uname(&u) == 0)
    assert(u.sysname[sizeof u.sysname - 1] == 0 && u.machine[sizeof u.machine - 1] == 0);
}

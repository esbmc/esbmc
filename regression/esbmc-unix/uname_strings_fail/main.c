#include <assert.h>
#include <sys/utsname.h>

int main(void)
{
  struct utsname u;
  u.release[0] = 0;
  if (uname(&u) == 0)
    // the call writes the name of the release
    assert(u.release[0] == 0);
}

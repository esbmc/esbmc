#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int main(void)
{
  char name[] = "/tmp/aXXXXXX", dir[] = "XXXXXX", bad[] = "/tmp/a";
  int fd = mkstemp(name);
  if (fd != -1)
  {
    assert(fd >= 0);
    assert(name[4] == '/' && name[5] == 'a' && name[12] == 0);
    assert(name[6] != 0 && name[11] != '/');
  }
  errno = 0;
  assert(mkstemp(bad) == -1 && errno == EINVAL);
  assert(bad[5] == 'a');

  char *d = mkdtemp(dir);
  assert(d == NULL || d == dir);

  char *t = tmpnam(NULL);
  if (t)
    assert(t[0] != 0);
  errno = 0;
  if (remove(name) != 0)
    assert(errno != 0);
}

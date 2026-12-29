#include <assert.h>
#include <errno.h>
#include <unistd.h>
int main(void)
{
  int fd = dup(1);
  assert(fd == -1 || (fd >= 0 && fd != 1));
  errno = 0;
  assert(dup(-1) == -1 && errno == EBADF);
  fd = dup2(1, 7);
  assert(fd == 7 || fd == -1);
  assert(dup2(1, -4) == -1);
}

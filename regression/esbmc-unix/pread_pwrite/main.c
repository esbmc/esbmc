#include <assert.h>
#include <errno.h>
#include <unistd.h>
int main(void)
{
  char b[2] = {1, 2};
  int fds[2];
  assert(pread(3, b, 2, -1) == -1 && errno == EINVAL);
  assert(b[0] == 1 && b[1] == 2);
  assert(pwrite(3, b, 2, -1) == -1 && errno == EINVAL);

  ssize_t n = pwrite(3, b, 2, 10);
  assert(n >= -1 && n <= 2);
  n = pread(3, b, 2, 10);
  assert(n >= -1 && n <= 2);

  if (pipe(fds) == 0)
    assert(pread(fds[0], b, 2, 0) == -1 && errno == ESPIPE);
}

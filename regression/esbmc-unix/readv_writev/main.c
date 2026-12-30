#include <assert.h>
#include <sys/uio.h>
#include <errno.h>
int main(void)
{
  char a[2] = {1, 1}, b[3] = {2, 2, 2};
  struct iovec v[2] = {{a, 2}, {b, 3}};
  long n = readv(3, v, 2);
  assert(n >= -1 && n <= 5);
  // the second buffer is filled after the first
  if (n == 1 || n == 2)
    assert(b[0] == 2);
  n = writev(3, v, 2);
  assert(n >= -1 && n <= 5);
  assert(readv(3, v, 0) == -1 && errno == EINVAL);
}

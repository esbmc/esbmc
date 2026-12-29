#include <assert.h>
#include <sys/uio.h>
int main(void)
{
  char a[2] = {1, 1}, b[3] = {2, 2, 2};
  struct iovec v[2] = {{a, 2}, {b, 3}};
  if (readv(3, v, 2) == 5)
    assert(b[2] == 2);
}

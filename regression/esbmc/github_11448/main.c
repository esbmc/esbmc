#include <assert.h>
#include <errno.h>
#include <stdlib.h>

int main(void)
{
  errno = 0;
  assert(aligned_alloc(3, 8) == NULL);
  assert(errno == EINVAL);
  errno = 5;
  void *p = aligned_alloc(16, 32);
  assert(p == NULL ? errno == ENOMEM : errno == 5);
  free(p);
  return 0;
}

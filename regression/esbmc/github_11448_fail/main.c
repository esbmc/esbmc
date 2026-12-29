#include <assert.h>
#include <errno.h>
#include <stdlib.h>

int main(void)
{
  errno = 0;
  assert(aligned_alloc(3, 8) == NULL);
  assert(errno == 0);
  return 0;
}

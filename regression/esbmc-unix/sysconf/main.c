#include <assert.h>
#include <unistd.h>
#include <errno.h>
int main(void)
{
  long page = sysconf(_SC_PAGESIZE);
  assert(page > 0);
  long open_max = sysconf(_SC_OPEN_MAX);
  assert(open_max >= -1);
  // the same as before
  assert(sysconf(_SC_PAGESIZE) == page);
  assert(sysconf(-5) == -1 && errno == EINVAL);
}

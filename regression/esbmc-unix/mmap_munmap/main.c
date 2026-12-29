#define _GNU_SOURCE
#include <assert.h>
#include <sys/mman.h>
#include <errno.h>
int main(void)
{
  char *p = mmap(
    0, 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED)
    return 0;
  assert(p[0] == 0 && p[7] == 0);
  p[7] = 3;
  assert(p[7] == 3);
  assert(munmap(p, 8) == 0);
  assert(munmap(p, 0) == -1 && errno == EINVAL);
}

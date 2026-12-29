#define _GNU_SOURCE
#include <assert.h>
#include <sys/mman.h>
int main(void)
{
  int rw = PROT_READ | PROT_WRITE, any = MAP_PRIVATE | MAP_ANONYMOUS;
  char *p = mmap(0, 8, rw, any, -1, 0);
  if (p == MAP_FAILED)
    return 0;
  p[1] = p[4] = 3;
  char *q = mmap(p + 4, 4, rw, any | MAP_FIXED, -1, 0);
  if (q == MAP_FAILED)
    return 0;
  assert(q == p + 4 && p[4] == 0);
  // not replaced
  assert(p[1] == 3);
  munmap(p, 8);
}

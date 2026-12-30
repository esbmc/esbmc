#define _GNU_SOURCE
#include <assert.h>
#include <sys/mman.h>
int main(void)
{
  int rw = PROT_READ | PROT_WRITE;
  char *p = mmap(0, 8, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED)
    return 0;
  if (mmap(p, 8, rw, MAP_PRIVATE | MAP_FIXED, 3, 0) == MAP_FAILED)
    return 0;
  // holds what the file does
  assert(p[0] == 0);
}

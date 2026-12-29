#define _GNU_SOURCE
#include <assert.h>
#include <sys/mman.h>
int main(void)
{
  char *p = mmap(
    0, 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED)
    return 0;
  munmap(p, 8);
  // no longer mapped
  return p[0];
}

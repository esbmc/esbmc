#define _GNU_SOURCE
#include <assert.h>
#include <sys/mman.h>
int main(void)
{
  char *p = mmap(0, 8, PROT_READ, MAP_PRIVATE, 3, 0);
  if (p == MAP_FAILED)
    return 0;
  return p[8];
}

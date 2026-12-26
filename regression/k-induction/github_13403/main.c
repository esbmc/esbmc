#include <stdint.h>
#include <stdlib.h>

union u
{
  char *p;
  uintptr_t n;
};

int main(void)
{
  char *p = malloc(4);
  if (!p)
    return 0;
  *p = 1;
  uintptr_t old = (uintptr_t)p;
  char *z = malloc(4);
  free(z);
  union u b;
  b.p = malloc(4);
  if (!b.p)
    return 0;
  *b.p = 2;
  __ESBMC_assert(b.n != old, "both live");
  __ESBMC_assert(*(char *)old == 1, "p keeps its value");
  return 0;
}

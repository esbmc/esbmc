#include <stdint.h>
#include <stdlib.h>

union u
{
  char *p;
  uintptr_t n;
};

int main(void)
{
  union u b;
  char *p = malloc(4);
  if (!p)
    return 0;
  uintptr_t old = (uintptr_t)p;
  free(p);
  b.p = malloc(4);
  if (!b.p)
    return 0;
  __ESBMC_assert(b.n != old, "no reuse");
  free(b.p);
  return 0;
}

#include <stdint.h>
#include <stdlib.h>

int main(void)
{
  uintptr_t old = 0;
  for (int i = 0; i < 3; i++)
  {
    char *p = malloc(4);
    if (!p)
      return 0;
    uintptr_t n = *(uintptr_t *)&p;
    __ESBMC_assert(n != 0, "p is not at address 0");
    __ESBMC_assert(i != 2 || n != old, "p is not at the freed address");
    old = n;
    free(p);
  }
  return 0;
}

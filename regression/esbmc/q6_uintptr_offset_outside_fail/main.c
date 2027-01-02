#include <stdint.h>
int a;
int b[64];
int main(void)
{
  int *p = (int *)((uintptr_t)&a + 64);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "a+64 can be inside b");
  return 0;
}

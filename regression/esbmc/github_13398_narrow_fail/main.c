#include <assert.h>
#include <stdint.h>

int main(void)
{
  int x = 7, y = 8;
  uintptr_t b[1];
  unsigned t = (unsigned)((uintptr_t)&x & ~(uintptr_t)3);
  __ESBMC_assume((uintptr_t)t == (uintptr_t)&x);
  b[0] = t;
  t = (unsigned)((uintptr_t)&y & ~(uintptr_t)3);
  __ESBMC_assume((uintptr_t)t == (uintptr_t)&y);
  int *q = (int *)b[0];
  assert(*q == 8);
}

#include <assert.h>
#include <stdint.h>

unsigned nondet_uint(void);

int main(void)
{
  int x = 7, y = 8;
  uintptr_t b[1];
  unsigned t = nondet_uint();
  __ESBMC_assume((uintptr_t)t == (uintptr_t)&x);
  b[0] = t;
  t = (unsigned)(uintptr_t)&y;
  __ESBMC_assume((uintptr_t)t == (uintptr_t)&y);
  int *q = (int *)b[0];
  assert(*q == 8);
}

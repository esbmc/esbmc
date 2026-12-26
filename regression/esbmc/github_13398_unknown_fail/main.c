#include <assert.h>
#include <stdint.h>

uintptr_t nondet_uintptr(void);

int main(void)
{
  int x = 7, y = 8;
  uintptr_t b[1];
  uintptr_t t = nondet_uintptr();
  __ESBMC_assume(t == (uintptr_t)&x);
  b[0] = t;
  t = (uintptr_t)&y;
  int *q = (int *)b[0];
  assert(*q == 8);
}

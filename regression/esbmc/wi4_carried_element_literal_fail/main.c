// A store into an array that holds a literal reads `t`, which is then
// reassigned.
#include <assert.h>
#include <stdint.h>

uintptr_t nondet_uintptr(void);

int main(void)
{
  int x = 7, y = 8;
  uintptr_t t = nondet_uintptr();
  __ESBMC_assume(t == (uintptr_t)&x);
  uintptr_t b[3] = {1, 2, 3};
  b[0] = t;
  t = (uintptr_t)&y;
  int *q = (int *)b[0];
  assert(*q == 8);
}

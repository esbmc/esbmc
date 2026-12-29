#include <assert.h>
#include <stdint.h>

static int one(void)
{
  return 1;
}

uintptr_t nondet_uintptr(void);

int main(void)
{
  uintptr_t n = nondet_uintptr();
  __ESBMC_assume(n == (uintptr_t)one);
  assert(n == (uintptr_t)&one);
  assert((uintptr_t)one + 1 == n + 1);
  assert((_Bool)one);
  uintptr_t held = (uintptr_t)one;
  assert(((int (*)(void))held)() == 1);
  return 0;
}

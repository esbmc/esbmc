#include <assert.h>
#include <stdint.h>

unsigned nondet_uint(void);

int main()
{
  _Alignas(8) unsigned char a[16];
  uintptr_t p = (uintptr_t)a;
  unsigned k = nondet_uint();
  __ESBMC_assume(k <= 40);
  assert(((p + k) & 7) == (k & 7));
  assert(((p - k) & 7) == (-k & 7));
  assert((p + k) % 4 == k % 4);
  assert(((p + k + 7) & ~(uintptr_t)7) - p == ((k + 7) & ~7u));
  assert((((intptr_t)a + 5) & -4) - (intptr_t)a == 4);
}

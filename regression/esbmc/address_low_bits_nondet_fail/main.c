#include <assert.h>
#include <stdint.h>

unsigned nondet_uint(void);

int main()
{
  _Alignas(8) unsigned char a[16];
  unsigned k = nondet_uint();
  __ESBMC_assume(k <= 40);
  assert((((uintptr_t)a + k) & 7) != 5);
}

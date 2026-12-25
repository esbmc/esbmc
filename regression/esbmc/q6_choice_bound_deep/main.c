#include <stdint.h>
#define T1(c, k) ((c) ? i < k : i > k)
#define T4(c, k) T1(T1(T1(T1(c, k), k + 1), k + 2), k + 3)
#define T16(c, k) T4(T4(T4(T4(c, k), k + 4), k + 8), k + 12)
int a[16];
int main(void)
{
  unsigned int n = __VERIFIER_nondet_uint();
  unsigned int i = __VERIFIER_nondet_uint();
  int *p = 0;
  if (T16(T16(i < n, n + 1), n + 17))
    p = (int *)((uintptr_t)a + 4 * i);
  __ESBMC_assert(p == 0 || (uintptr_t)p == (uintptr_t)a + 4 * i, "p");
  return 0;
}

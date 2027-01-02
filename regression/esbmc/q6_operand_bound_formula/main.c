#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int a = __VERIFIER_nondet_int();
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned int n = __VERIFIER_nondet_uint();
  *(int *)(base + 4 * (a > 7)) = 1;
  if (i < 16 && n < 4)
  {
    *(int *)(base + 4 * (i >> n)) = 2;
    *(int *)(base + 4 * (1u << n)) = 3;
    *(int *)(base + 4 * (i / (n + 1))) = 4;
  }
  unsigned char c = __VERIFIER_nondet_uchar();
  if (a >= 0 && a < 16 && c < 4)
    *(int *)(base + 4 * (a >> c)) = 4;
  __ESBMC_assert(g[0] <= 4, "last store");
  return 0;
}

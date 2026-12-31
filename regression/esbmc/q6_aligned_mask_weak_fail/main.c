#include <stdint.h>
char c[3];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 2);
  /* c is only 2-aligned, so the mask may move below it */
  char *p = (char *)(((uintptr_t)c + i) & ~(uintptr_t)3);
  __ESBMC_assert(p == c, "p is c");
  return 0;
}

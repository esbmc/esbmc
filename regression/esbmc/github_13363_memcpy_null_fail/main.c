#include <string.h>

int nondet_int(void);
unsigned nondet_uint(void);

int main(void)
{
  int s[2] = {7, 8};
  int d[2];
  int *p = nondet_int() ? d : 0;
  unsigned n = nondet_uint();
  __ESBMC_assume(n > 0 && n <= sizeof d);
  memcpy(p, s, n);
  return 0;
}

#include <stdint.h>

unsigned long nondet_ulong(void);
char *nondet_ptr(void);
char a[2];

int main(void)
{
  char *q = (char *)(uintptr_t)nondet_ulong();
  char *p = nondet_ptr();
  __ESBMC_assume(p == &a[0] || p == 0);
  __ESBMC_assume(q != p);
  return *p;
}

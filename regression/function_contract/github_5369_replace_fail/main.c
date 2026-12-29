/* A contract without an assigns clause does not limit what the replaced call
 * writes, here through a void pointer. A global would hide the bug: replacing
 * the call writes it (#5369). */
#include <assert.h>

unsigned long nondet_ulong(void);

void store(void *q)
{
  __ESBMC_requires(1);
  __ESBMC_ensures(1);
  *(int *)q = 5;
}

int main(void)
{
  int *p = (int *)nondet_ulong();
  int a = *p;
  store(p);
  assert(a == *p);
  return 0;
}

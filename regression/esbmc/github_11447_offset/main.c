/* #11447: the byte offset into *p is read at the call, before f moves p. */
#include <assert.h>
int nondet_int(void);
long long s, t;
short *p;
short f(void) { p = (short *)((char *)&t + 6); return 1; }
int main(void)
{
  int k = nondet_int();
  __ESBMC_assume(k == 0 || k == 2);
  p = (short *)((char *)&s + k);
  *p = f();
  /* p read before f: s bytes k..k+1 written; after f: t bytes 6..7. Either
     way s bytes 6..7 stay 0. */
  assert((s >> 48) == 0);
  return 0;
}

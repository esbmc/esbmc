/* #11447: the byte offset into *p is read at the call, before f moves p. */
#include <assert.h>
int nondet_int(void);
long long s;
long long t[2];
short *p;
short f(void) { p = (short *)((char *)t + 10); return 1; }
int main(void)
{
  int k = nondet_int();
  __ESBMC_assume(k == 0 || k == 2);
  p = (short *)((char *)&s + k);
  *p = f();
  /* violated in every sequencing: either s or t[1] receives 1 */
  assert(s == 0 && t[1] == 0);
  return 0;
}

/* #11447: *p = f() writes at the offset p has before or after f moves it. */
#include <assert.h>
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

/* github #12007: --ir must keep an unsigned nondet value non-negative */
#include <assert.h>
unsigned long long nondet_ulonglong(void);
int main(void)
{
  unsigned long long a = nondet_ulonglong();
  __ESBMC_assume(a < 1000);
  unsigned __int128 x = a;
  assert((x >> 70) == 0);
  return 0;
}

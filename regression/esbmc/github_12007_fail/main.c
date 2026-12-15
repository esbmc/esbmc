/* github #12007: counterpart, the bound still admits a real violation */
#include <assert.h>
unsigned long long nondet_ulonglong(void);
int main(void)
{
  unsigned long long a = nondet_ulonglong();
  __ESBMC_assume(a < 1000);
  assert(a < 500);
  return 0;
}

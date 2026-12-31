#include <assert.h>
#include <string.h>

double nondet_double(void);

int main(void)
{
  double x = nondet_double();
  __ESBMC_assume(x > 1.0 && x < 2.0);
  x = x + 1.5;
  unsigned long long bits;
  memcpy(&bits, &x, sizeof bits);
  assert(bits != 0x7ff8000000000000ULL);
  return 0;
}

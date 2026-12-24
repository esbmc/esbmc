#include <assert.h>
#include <string.h>

double nondet_double(void);

int main(void)
{
  double x = nondet_double();
  x = x - x;
  unsigned long long bits;
  memcpy(&bits, &x, sizeof bits);
  assert(bits != 0x7ff8000000000000ULL);
  return 0;
}

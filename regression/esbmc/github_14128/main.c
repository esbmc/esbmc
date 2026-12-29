#include <assert.h>

int main(void)
{
  // a loop ends only if ESBMC can evaluate its bound
  float f = 1.5f;
  unsigned n = (*(unsigned *)&f >> 23) - 124;
  unsigned i = 0;
  while (i < n)
    i++;
  assert(i == 3);

  double d = -2.0;
  long long bits = *(long long *)&d;
  assert(bits < 0);
  i = 0;
  while (i < ((bits >> 52) & 0x7ff) - 1020)
    i++;
  assert(i == 4);

  unsigned u = 0x40a00000;
  i = 0;
  while (i < *(float *)&u)
    i++;
  assert(i == 5);
}

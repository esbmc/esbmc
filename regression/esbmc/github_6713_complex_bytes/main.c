#include <assert.h>
#include <string.h>
unsigned nondet_uint(void);
struct pair
{
  float re, im;
};
int main(void)
{
  _Complex float z = 1.0f + 2.0fi;

  /* one scalar spanning both parts, read and written */
  unsigned long long u = *(unsigned long long *)&z;
  assert(u == 0x400000003f800000ull);
  *(unsigned long long *)&z = 0x3f80000040000000ull;
  assert(__real__ z == 2 && __imag__ z == 1);

  /* a scalar as a complex */
  _Complex float w = *(_Complex float *)&u;
  assert(__real__ w == 1 && __imag__ w == 2);

  /* a struct of the same layout */
  struct pair *p = (struct pair *)&z;
  struct pair copy = *p;
  assert(copy.re == 2 && copy.im == 1);

  /* single bytes: 1.0f is 00 00 80 3f, 2.0f is 00 00 00 40 */
  unsigned char *b = (unsigned char *)&w;
  unsigned i = nondet_uint() % 8;
  unsigned char expect[8] = {0, 0, 0x80, 0x3f, 0, 0, 0, 0x40};
  assert(b[i] == expect[i]);
  b[7] = 0xc0;
  assert(__real__ w == 1 && __imag__ w == -2);

  float g[2];
  memcpy(g, &w, sizeof w);
  assert(g[0] == 1 && g[1] == -2);
  return 0;
}

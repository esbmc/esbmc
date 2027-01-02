#include <assert.h>
unsigned nondet_uint(void);
struct pair
{
  double re, im;
};
struct q
{
  int k;
  _Complex double z;
};
int main(void)
{
  struct q s[2] = {{1, 1.0 + 2.0i}, {2, 3.0 + 4.0i}};
  unsigned i = nondet_uint() % 2;
  struct pair *p = (struct pair *)&s[i].z;
  struct pair c = *p;
  assert(c.re == 1 + 2 * i && c.im == 2 + 2 * i);
  struct pair n = {8, 9};
  *p = n;
  assert(__real__ s[i].z == 8 && __imag__ s[i].z == 9 && s[i].k == 1 + i);
  return 0;
}

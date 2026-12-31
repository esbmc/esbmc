#include <assert.h>
struct in
{
  unsigned char a[4];
  unsigned long len;
};
struct mid
{
  struct in i;
  struct in p[2];
};
struct out
{
  struct mid m;
};
unsigned nondet_uint(void);

int main(void)
{
  struct out o = {{{{0}, 3}, {{{0}, 3}, {{0}, 3}}}};
  unsigned x = nondet_uint();
  if (x == 94)
    o.m.p[x % 2].a[x % 4] = x;
  unsigned n = 0;
  for (unsigned long q = 0; q < o.m.i.len; q++)
    n++;
  assert(n == 3);
  assert(o.m.p[0].a[2] == (x == 94 ? 94 : 0));
}

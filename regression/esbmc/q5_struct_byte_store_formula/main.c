#include <assert.h>

unsigned nondet_uint();
unsigned char nondet_uchar();

struct s
{
  unsigned char a;
  unsigned short b;
  unsigned int c;
  unsigned long long d;
};

int main()
{
  struct s x = {0};
  unsigned o = nondet_uint();
  __ESBMC_assume(o < sizeof(x));
  unsigned char v = nondet_uchar();
  ((unsigned char *)&x)[o] = v;

  unsigned p = nondet_uint();
  __ESBMC_assume(p < sizeof(x) && p != o);
  assert(((unsigned char *)&x)[o] == v);
  assert(((unsigned char *)&x)[p] == 0);
  if (o == 0)
    assert(x.a == v);
  if (o == 3)
    assert(x.b == (unsigned short)(v << 8));
  if (o == 6)
    assert(x.c == (unsigned)v << 16);
  if (o == 15)
    assert(x.d == (unsigned long long)v << 56);
  return 0;
}

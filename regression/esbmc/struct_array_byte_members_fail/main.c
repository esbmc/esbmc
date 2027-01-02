#include <assert.h>
unsigned nondet_uint();
struct inner
{
  short a[3];
  char c;
};
struct outer
{
  int head;
  struct inner in0, in1;
  unsigned char tail[200];
  long last;
};
int main()
{
  struct outer o = {0x04030201, {{0x0605, 7, 8}, 9}, {{10, 11, 0x0d0c}, 14}};
  unsigned char *p = (unsigned char *)&o;
  unsigned i = nondet_uint();
  __ESBMC_assume(i < sizeof(o));
  unsigned char before = p[i];
  if (i < 4)
    assert(before == i + 1);
  if (i == 5)
    assert(before == 6);
  if (i == 16 || i == 17)
    assert(before == i - 4);
  p[i] = 0xab;
  assert(p[i] == 0xab);
  if (i == 17)
    assert(o.in1.a[2] == (short)0xab0c && o.in1.c == 14);
  if (i == 22)
    assert(o.tail[2] == 0xab && o.tail[1] == 0);
  if (i == 231)
    assert((unsigned long)o.last == 0xab00000000000000ul);
  if (i >= 4)
    assert(o.head == 0x04030201);
  assert(o.head == 0x04030201);
  return 0;
}

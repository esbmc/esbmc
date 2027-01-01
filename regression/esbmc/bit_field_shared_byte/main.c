#include <assert.h>

struct s
{
  unsigned a : 3;
  unsigned b : 10;
  unsigned c : 11;
  unsigned d : 8;
};

int main(void)
{
  struct s v = {1, 1023, 0, 6};
  unsigned char *p = (unsigned char *)&v;

  // byte 1 holds the high bits of b and the low bits of c
  assert(p[1] == 31);
  p[1] = 32;
  assert(v.a == 1 && v.b == 31 && v.c == 1 && v.d == 6);

  // the upper half holds the high bits of c, and d
  unsigned short *h = (unsigned short *)&v;
  assert(h[1] == 6 << 8);
  h[1] = 7 << 8 | 1;
  assert(v.b == 31 && v.c == 9 && v.d == 7);
}

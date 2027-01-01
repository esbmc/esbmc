#include <assert.h>

struct s
{
  unsigned a : 3;
  unsigned b : 10;
  unsigned c : 11;
};

int main(void)
{
  struct s v = {0, 0, 0};
  unsigned char *p = (unsigned char *)&v;
  p[1] = 32;
  // bit 5 of byte 1 is the lowest bit of c
  assert(v.c == 0);
}

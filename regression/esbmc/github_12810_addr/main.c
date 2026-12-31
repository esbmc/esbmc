#include <assert.h>

struct address
{
  unsigned long a;
};

int main()
{
  int x = 1, y = 2, z = 3;
  int *ps[2] = {&x, &y};
  _Bool c;
  struct address k = *(struct address *)&ps[c];
  assert(k.a == (unsigned long)(c ? &y : &x));
  k.a = (unsigned long)&z;
  *(struct address *)&ps[c] = k;
  *ps[c] = 6;
  assert(z == 6 && x == 1 && y == 2);
}

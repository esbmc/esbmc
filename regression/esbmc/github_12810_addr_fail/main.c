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
  struct address k = {(unsigned long)&z};
  *(struct address *)&ps[c] = k;
  *ps[c] = 6;
  assert(z == 3);
}

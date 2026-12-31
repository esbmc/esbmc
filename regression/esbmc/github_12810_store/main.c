#include <assert.h>

struct inner
{
  int *a;
};
struct outer
{
  struct inner i;
};

int main()
{
  int x = 1, y = 2, z = 3;
  int *ps[2] = {&x, &y};
  _Bool c;
  struct outer v = {{&z}};
  *(struct outer *)&ps[c] = v;
  *ps[c] = 6;
  assert(z == 6 && x == 1 && y == 2);
  assert(ps[!c] == (c ? &x : &y));
}

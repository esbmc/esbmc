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
  int x = 1, y = 2;
  int *p = &x;
  struct outer v = {{&y}};
  *(struct outer *)&p = v;
  *p = 6;
  assert(x == 1 && y == 6);
}

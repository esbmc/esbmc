#include <assert.h>

struct wrapper
{
  int *a;
};

int main()
{
  int x = 1, y = 2;
  int *ps[2] = {&x, &y};
  _Bool c;
  struct wrapper k = *(struct wrapper *)&ps[c];
  assert(*k.a == (c ? 2 : 1));
}

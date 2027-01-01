#include <assert.h>

struct ops
{
  void (*fn)(void);
};

int x;

void h(void)
{
  x = 1;
}

struct ops o = {h}, p = {h};

int main(void)
{
  for (int i = 0; i < 6; i++)
  {
    struct ops t = o;
    o = p;
    p = t;
  }
  o.fn();
  assert(x == 0);
}

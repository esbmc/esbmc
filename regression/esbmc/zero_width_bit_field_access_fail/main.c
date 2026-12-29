#include <assert.h>

struct s
{
  int : 0;
  unsigned short a;
  int : 0;
  int b;
};

int main(void)
{
  struct s v = {1, 2}, *p = &v;
  p->b = 4;
  assert(v.b == 2);
}

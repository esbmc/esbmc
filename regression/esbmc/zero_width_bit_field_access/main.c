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
  unsigned char *q = (unsigned char *)p;
  p->a = 3;
  p->b = 4;
  assert(q[0] == 3 && q[4] == 4);
}

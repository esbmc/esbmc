#include <assert.h>

struct address
{
  unsigned long a;
};

int main()
{
  int x = 1, y = 2;
  int *p = &x;
  struct address v = {(unsigned long)&y};
  *(struct address *)&p = v;
  *p = 6;
  assert(x == 1 && y == 6);
}

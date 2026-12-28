#include <assert.h>

unsigned nondet_uint(void);

int main(void)
{
  unsigned x = 0, y = 0;
  while (nondet_uint())
  {
    x++;
    y++;
    assert(x == y);
  }
  return 0;
}

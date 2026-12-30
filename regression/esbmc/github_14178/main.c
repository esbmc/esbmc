#include <assert.h>

struct
{
  signed int f : 1;
  unsigned int u : 1;
} s;

int main(void)
{
  s.f = 1 == 1;
  s.u = 1 == 1;
  assert(s.f == -1);
  assert(s.u == 1);
  s.f = 1 == 2;
  assert(s.f == 0);
  return 0;
}

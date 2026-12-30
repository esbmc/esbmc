#include <assert.h>

struct
{
  signed int f : 1;
} s;

int main(void)
{
  s.f = 1 == 1;
  assert(s.f == 1);
  return 0;
}

#include <cassert>
#include <cstdlib>

long nondet_long();

int main()
{
  long l = nondet_long();
  if (l >= 0 || l < -0x200000000L)
    return 0;
  assert(std::abs(l) == -l);
  assert(std::abs(-2.5) == 2.5);
  return 0;
}

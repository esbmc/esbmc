#include <cassert>
#include <cmath>

int nondet_int();

int main()
{
  int n = nondet_int();
  if (n < 0 || n > 9)
    return 0;
  assert(std::fmod(n, 4) != 3.0);
  return 0;
}

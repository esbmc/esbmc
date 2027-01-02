#include <cassert>
#include <cmath>

int main()
{
  // Nothing keeps the result between the ends.
  double t;
  assert(std::lerp(2.0, 4.0, t) <= 4.0);
}

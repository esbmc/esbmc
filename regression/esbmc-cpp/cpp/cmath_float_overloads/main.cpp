#include <cassert>
#include <cmath>

int main()
{
  float two = 2, three = 3, four = 4;
  assert(std::pow(two, three) == 8);
  assert(std::hypot(three, four) == 5);
  assert(std::atan2(0.0f, two) == 0 && std::tan(0.0f) == 0);
  return 0;
}

#include <cassert>
#include <string>

int main()
{
  assert(std::to_string(1.5) == "1.500000");
  assert(std::to_string(-0.25f) == "-0.250000");
  assert(std::to_string(2.0L) == "2.000000");
}

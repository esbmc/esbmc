#include <cassert>
#include <functional>

int main()
{
  auto f = std::bind(std::minus<int>(), std::placeholders::_1, 1);
  assert(f(3) == 1);
}

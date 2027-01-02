#include <cassert>
#include <functional>

int subtract(int a, int b)
{
  return a - b;
}

int main()
{
  // The bound argument is the first one.
  auto minus_ten = std::bind_front(subtract, 10);
  assert(minus_ten(4) == -6);
}

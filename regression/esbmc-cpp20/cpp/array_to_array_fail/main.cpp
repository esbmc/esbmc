#include <cassert>
#include <array>

int main()
{
  auto a = std::to_array({1, 2, 3});
  assert(a[2] == 2);
}

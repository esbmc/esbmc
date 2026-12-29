#include <array>
#include <cassert>

int main()
{
  std::array<int, 3> a = {1, 2, 3};
  assert(*a.rbegin() == 3);
  assert(*(a.rend() - 1) == 1);
  assert(*a.crbegin() == 3);
  assert(*(a.crend() - 1) == 1);

  int s = 0;
  for (auto it = a.rbegin(); it != a.rend(); ++it)
    s = s * 10 + *it;
  assert(s == 321);

  const std::array<int, 3> c = {4, 5, 6};
  assert(*c.rbegin() == 6);
  return 0;
}

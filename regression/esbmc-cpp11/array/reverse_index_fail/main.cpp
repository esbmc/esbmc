#include <array>

int main()
{
  std::array<int, 3> a = {1, 2, 3};
  auto it = a.rbegin();
  return it[3];
}

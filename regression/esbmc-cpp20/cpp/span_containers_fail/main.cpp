#include <cassert>
#include <span>
#include <vector>

int main()
{
  std::vector<int> v{1, 2, 3};
  std::span<const int> s(v);
  s[3];
}

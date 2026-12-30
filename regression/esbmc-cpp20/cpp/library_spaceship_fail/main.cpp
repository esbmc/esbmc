#include <cassert>
#include <compare>
#include <vector>

int main()
{
  std::vector<int> a{1, 2}, b{1, 3};
  assert((a <=> b) >= 0);
}

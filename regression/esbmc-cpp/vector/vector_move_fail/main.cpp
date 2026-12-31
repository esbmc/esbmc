#include <cassert>
#include <utility>
#include <vector>

int main()
{
  std::vector<int> a(2, 7);
  std::vector<int> b = std::move(a);
  assert(a.size() == 2);
}

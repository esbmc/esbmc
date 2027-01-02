#include <cassert>
#include <utility>
#include <vector>

int main()
{
  std::vector<int> a(2, 7);
  int *first = &a[0];

  std::vector<int> b = std::move(a);
  assert(a.empty() && b.size() == 2 && &b[0] == first);

  a = std::move(b);
  assert(b.empty() && a.size() == 2 && &a[0] == first);

  b.push_back(3);
  a.swap(b);
  assert(a.size() == 1 && a[0] == 3);
  assert(b.size() == 2 && &b[0] == first && *first == 7);
}

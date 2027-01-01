#include <cassert>
#include <list>
#include <vector>

int main()
{
  std::list<int> a{1, 2};
  auto it = a.insert(a.end(), {3, 4});
  assert(*it == 3 && a.size() == 4 && a.back() == 4);
  it = a.insert(a.begin(), 2, 7);
  assert(it == a.begin() && *it == 7 && a.size() == 6);

  std::vector<int> v{5, 6};
  it = a.insert(a.end(), v.begin(), v.end());
  assert(*it == 5 && a.insert(it, v.end(), v.end()) == it);
}

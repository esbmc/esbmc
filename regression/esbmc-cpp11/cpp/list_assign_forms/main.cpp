#include <cassert>
#include <list>
#include <vector>

int main()
{
  std::vector<int> v{5, 6};
  std::list<int> a{1, 2, 3};
  assert(a.erase(a.begin(), a.end()) == a.end() && a.empty());
  a.assign(v.begin(), v.end());
  assert(a.size() == 2 && a.back() == 6);
  a.assign({8});
  assert(a.size() == 1 && a.front() == 8);
}

#include <unordered_set>
#include <cassert>

int main()
{
  std::unordered_multiset<int> c;
  c.insert(1);
  c.insert(2);
  c.clear();
  assert(c.size() == 0 && c.empty());
  c.insert(7);
  assert(c.size() == 1);
  auto it = c.begin();
  assert(*it == 7);
  return 0;
}

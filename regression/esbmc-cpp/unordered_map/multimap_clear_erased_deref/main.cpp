#include <unordered_map>
#include <cassert>

int main()
{
  std::unordered_multimap<int,int> c;
  c.emplace(1, 1);
  c.emplace(2, 2);
  c.clear();
  assert(c.size() == 0 && c.empty());
  c.emplace(7, 7);
  assert(c.size() == 1);
  auto it = c.begin();
  assert(it->second == 7);
  return 0;
}

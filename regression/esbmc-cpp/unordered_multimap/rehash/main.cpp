#include <unordered_map>
#include <cassert>

int main()
{
  std::unordered_multimap<int, int> m;
  m.insert(std::make_pair(1, 10));
  m.insert(std::make_pair(1, 20));
  m.rehash(64);
  m.reserve(8);
  assert(m.size() == 2);
  assert(m.count(1) == 2);
  return 0;
}

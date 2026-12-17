#include <unordered_set>
#include <cassert>

int main()
{
  std::unordered_multiset<int> s;
  s.insert(1);
  s.insert(1);
  s.rehash(64);
  s.reserve(8);
  assert(s.size() == 2);
  assert(s.count(1) != 2);
  return 0;
}

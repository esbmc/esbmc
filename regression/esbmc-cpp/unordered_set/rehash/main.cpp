#include <unordered_set>
#include <cassert>

int main()
{
  std::unordered_set<int> s;
  s.insert(1);
  s.insert(2);
  s.rehash(64);
  s.reserve(8);
  assert(s.size() == 2);
  assert(s.count(2) == 1);
  return 0;
}

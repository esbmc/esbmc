#include <unordered_set>
#include <cassert>

int main()
{
  std::unordered_multiset<int> c;
  c.insert(1);
  auto it = c.find(1);
  c.rehash(64);
  return *it;
}

#include <unordered_map>
#include <cassert>

int main()
{
  std::unordered_multimap<int, int> c;
  c.insert({1, 1});
  auto it = c.find(1);
  const int &r = it->second;
  c.rehash(64);
  // Rehashing invalidates iterators, not references.
  assert(r == 1);
  it = c.find(1);
  assert(it->second == 1);
  c.reserve(8);
  it = c.begin();
  assert(it->second == 1);
  assert(++it == c.end());
  return 0;
}

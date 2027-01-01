#include <cassert>
#include <unordered_map>
#include <utility>

int main()
{
  std::unordered_multimap<int, int> c, d;
  c.insert({1, 1});
  d.insert({1, 1});
  auto it = c.begin();
  auto other = d.begin();
  c.swap(d); // keeps iterators valid
  assert(it->first == 1 && other->first == 1);
  std::swap(c, d);
  assert(it->first == 1 && other->first == 1);

  c = d;
  assert(other->first == 1);
  it = c.begin();
  assert(it->first == 1);
  assert(++it == c.end());
}
